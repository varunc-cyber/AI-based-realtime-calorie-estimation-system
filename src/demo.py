import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import math
import time
import threading
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"

# Must remain compatible with the trained recognition model.
NUM_FRAMES = 30
NUM_FEATURES = 132

# The old version used 90 frames and rebuilt a 90x132 NumPy array
# on every camera frame. We retain the same temporal coverage but
# do inference less frequently.
WINDOW_SIZE = 90

# Recognition inference frequency.
# 4 = approximately every fourth processed frame.
# Increase to 5/6 on a weak CPU/GPU.
RECOGNITION_EVERY_N_FRAMES = 4

# Recognition probability smoothing.
PROBABILITY_HISTORY = 5

# Recognition switch debounce.
RECOGNITION_SWITCH_FRAMES = 3

OTHER_THRESHOLD = 0.65
OTHER_REQUIRED_COUNT = 3

# Pose quality.
MIN_VISIBILITY = 0.45
MIN_VISIBLE_REQUIRED = 10

# Camera.
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Drawing.
DRAW_SKELETON = True

# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_NAMES = [
    "abs",
    "back",
    "bicep_curl",
    "push_up",
    "shoulder",
    "squat",
    "tricep",
    "other"
]

SUPPORTED_FORM_EXERCISES = {
    "ABS",
    "BICEP_CURL",
    "SHOULDER",
    "SQUAT",
    "TRICEP"
}


# ============================================================
# LANDMARK CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (11, 12),
    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (27, 29), (27, 31),
    (24, 26), (26, 28),
    (28, 30), (30, 32),
    (29, 31), (30, 32)
]


# ============================================================
# COUNTER THRESHOLDS
#
# These retain the existing project's basic thresholds but use
# hysteresis + confirmation so one noisy frame cannot create a rep.
# ============================================================

SQUAT_DOWN = 135.0
SQUAT_UP = 160.0
SQUAT_CONFIRM = 3

BICEP_EXTENDED = 150.0
BICEP_CURL = 60.0
BICEP_CONFIRM = 2

SHOULDER_UP = 100.0
SHOULDER_DOWN = 70.0
SHOULDER_CONFIRM = 2

ABS_BEND = 15.0
ABS_CENTER = 8.0
ABS_CONFIRM = 3

TRICEP_FLEX = 100.0
TRICEP_EXTEND = 130.0
TRICEP_MAX_ASYMMETRY = 40.0
TRICEP_CONFIRM = 2


# ============================================================
# FORM QUALITY THRESHOLDS
#
# These are intentionally separated from the rep-count thresholds.
# A movement can count as a rep while still being PARTIAL or POOR.
# ============================================================

# SQUAT
SQUAT_GOOD_DEPTH = 100.0
SQUAT_PARTIAL_DEPTH = 125.0
SQUAT_GOOD_TORSO = 35.0
SQUAT_PARTIAL_TORSO = 50.0

# BICEP
BICEP_GOOD_FLEX = 60.0
BICEP_PARTIAL_FLEX = 85.0
BICEP_GOOD_EXTEND = 150.0
BICEP_PARTIAL_EXTEND = 125.0

# SHOULDER
SHOULDER_GOOD_LOW = 70.0
SHOULDER_GOOD_HIGH = 100.0
SHOULDER_PARTIAL_LOW = 82.0
SHOULDER_PARTIAL_HIGH = 92.0
SHOULDER_GOOD_ASYMMETRY = 20.0
SHOULDER_PARTIAL_ASYMMETRY = 35.0

# ABS
ABS_GOOD_BEND = 25.0
ABS_PARTIAL_BEND = 15.0

# TRICEP
TRICEP_GOOD_FLEX = 100.0
TRICEP_PARTIAL_FLEX = 115.0
TRICEP_GOOD_EXTEND = 130.0
TRICEP_PARTIAL_EXTEND = 115.0
TRICEP_GOOD_ASYMMETRY = 25.0
TRICEP_PARTIAL_ASYMMETRY = 40.0


# ============================================================
# MATH / POSE HELPERS
# ============================================================

def calculate_angle(a, b, c):
    """
    Angle ABC in degrees.

    Uses vectors from B to A and B to C.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)

    ba = a - b
    bc = c - b

    denom = (
        np.linalg.norm(ba)
        *
        np.linalg.norm(bc)
    )

    if denom < 1e-7:
        return np.nan

    cosine = np.dot(ba, bc) / denom
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def torso_angle(landmarks):
    """
    Torso angle relative to vertical.
    Uses shoulder-center and hip-center.
    """
    ls = landmarks[11]
    rs = landmarks[12]
    lh = landmarks[23]
    rh = landmarks[24]

    sx = (ls.x + rs.x) * 0.5
    sy = (ls.y + rs.y) * 0.5

    hx = (lh.x + rh.x) * 0.5
    hy = (lh.y + rh.y) * 0.5

    dx = sx - hx
    dy = sy - hy

    if abs(dx) + abs(dy) < 1e-7:
        return np.nan

    return float(
        abs(
            np.degrees(
                np.arctan2(dx, -dy)
            )
        )
    )


def landmark_angle(landmarks, a, b, c):
    return calculate_angle(
        (landmarks[a].x, landmarks[a].y),
        (landmarks[b].x, landmarks[b].y),
        (landmarks[c].x, landmarks[c].y)
    )


def visible(landmarks, indices):
    return all(
        getattr(landmarks[i], "visibility", 1.0)
        >= MIN_VISIBILITY
        for i in indices
    )


def pose_is_usable(landmarks):
    if landmarks is None or len(landmarks) < 33:
        return False

    count = sum(
        getattr(lm, "visibility", 1.0)
        >= MIN_VISIBILITY
        for lm in landmarks
    )

    return count >= MIN_VISIBLE_REQUIRED


def pose_features(landmarks):
    """
    Exactly 33 * 4 = 132 features, matching the existing model.
    """
    features = np.empty(
        NUM_FEATURES,
        dtype=np.float32
    )

    k = 0

    for lm in landmarks:
        features[k] = lm.x
        features[k + 1] = lm.y
        features[k + 2] = lm.z
        features[k + 3] = getattr(
            lm,
            "visibility",
            1.0
        )
        k += 4

    return features


def draw_skeleton(frame, landmarks):
    h, w = frame.shape[:2]

    for a, b in POSE_CONNECTIONS:
        la = landmarks[a]
        lb = landmarks[b]

        if (
            getattr(la, "visibility", 1.0) < 0.30
            or
            getattr(lb, "visibility", 1.0) < 0.30
        ):
            continue

        x1 = int(np.clip(la.x * w, 0, w - 1))
        y1 = int(np.clip(la.y * h, 0, h - 1))
        x2 = int(np.clip(lb.x * w, 0, w - 1))
        y2 = int(np.clip(lb.y * h, 0, h - 1))

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    for lm in landmarks:
        if getattr(lm, "visibility", 1.0) < 0.30:
            continue

        x = int(np.clip(lm.x * w, 0, w - 1))
        y = int(np.clip(lm.y * h, 0, h - 1))

        cv2.circle(
            frame,
            (x, y),
            3,
            (0, 255, 0),
            -1
        )


# ============================================================
# LATEST-FRAME CAMERA
#
# The old code reads every frame synchronously. If inference takes
# longer than the camera period, frames queue and the UI becomes
# delayed. This worker always keeps only the newest frame.
# ============================================================

class LatestFrameCamera:

    def __init__(self, index=0):
        self.cap = cv2.VideoCapture(index)

        if not self.cap.isOpened():
            raise RuntimeError(
                "Could not open webcam."
            )

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )
        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )
        self.cap.set(
            cv2.CAP_PROP_FPS,
            CAMERA_FPS
        )

        # Some backends ignore this, but when supported it prevents
        # the capture backend from building a large frame queue.
        try:
            self.cap.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )
        except Exception:
            pass

        self.lock = threading.Lock()
        self.frame = None
        self.stopped = False

        self.thread = threading.Thread(
            target=self._reader,
            daemon=True
        )
        self.thread.start()

    def _reader(self):

        while not self.stopped:

            ok, frame = self.cap.read()

            if not ok:
                time.sleep(0.005)
                continue

            with self.lock:
                self.frame = frame

    def read(self):

        with self.lock:

            if self.frame is None:
                return None

            return self.frame.copy()

    def stop(self):

        self.stopped = True

        if self.thread.is_alive():
            self.thread.join(
                timeout=1.0
            )

        self.cap.release()


# ============================================================
# REP COUNTER
# ============================================================

class RepCounter:

    def reset(self):

        self.reps = {
            "SQUAT": 0,
            "BICEP_CURL": 0,
            "SHOULDER": 0,
            "ABS": 0,
            "TRICEP": 0
        }

        self.exercise = None
        self.stage = "WAIT"

        self.squat_down_hits = 0
        self.squat_up_hits = 0
        self.squat_smoothed = None

        self.bicep_extended_hits = 0
        self.bicep_curl_hits = 0

        self.shoulder_up_hits = 0
        self.shoulder_down_hits = 0

        self.abs_bend_hits = 0
        self.abs_center_hits = 0

        self.tricep_flex_hits = 0
        self.tricep_extend_hits = 0
        self.tricep_initialized = False

        self.last_angle_text = ""

    def __init__(self):
        self.reset()

    def set_exercise(self, exercise):

        if self.exercise == exercise:
            return

        self.exercise = exercise
        self.stage = "WAIT"

        self.squat_down_hits = 0
        self.squat_up_hits = 0
        self.squat_smoothed = None

        self.bicep_extended_hits = 0
        self.bicep_curl_hits = 0

        self.shoulder_up_hits = 0
        self.shoulder_down_hits = 0

        self.abs_bend_hits = 0
        self.abs_center_hits = 0

        self.tricep_flex_hits = 0
        self.tricep_extend_hits = 0
        self.tricep_initialized = False

    def update(self, exercise, landmarks):

        self.set_exercise(exercise)

        if exercise == "SQUAT":
            return self._squat(landmarks)

        if exercise == "BICEP_CURL":
            return self._bicep(landmarks)

        if exercise == "SHOULDER":
            return self._shoulder(landmarks)

        if exercise == "ABS":
            return self._abs(landmarks)

        if exercise == "TRICEP":
            return self._tricep(landmarks)

        return (
            self.reps.get(exercise, 0),
            "N/A",
            "No counter"
        )

    def _squat(self, lm):

        if not visible(lm, [23, 25, 27]):
            return (
                self.reps["SQUAT"],
                self.stage,
                "Knee landmarks low visibility"
            )

        angle = landmark_angle(
            lm,
            23,
            25,
            27
        )

        if not np.isfinite(angle):
            return (
                self.reps["SQUAT"],
                self.stage,
                "Invalid knee angle"
            )

        if self.squat_smoothed is None:
            self.squat_smoothed = angle
        else:
            # Moderate smoothing: enough to reject jitter but still
            # responsive.
            self.squat_smoothed = (
                0.35 * angle
                +
                0.65 * self.squat_smoothed
            )

        angle = self.squat_smoothed

        if self.stage in ("WAIT", "UP"):

            self.stage = "UP"

            if angle <= SQUAT_DOWN:
                self.squat_down_hits += 1
            else:
                self.squat_down_hits = 0

            self.squat_up_hits = 0

            if self.squat_down_hits >= SQUAT_CONFIRM:
                self.stage = "DOWN"
                self.squat_down_hits = 0

        elif self.stage == "DOWN":

            if angle >= SQUAT_UP:
                self.squat_up_hits += 1
            else:
                self.squat_up_hits = 0

            self.squat_down_hits = 0

            if self.squat_up_hits >= SQUAT_CONFIRM:

                self.reps["SQUAT"] += 1
                self.stage = "UP"
                self.squat_up_hits = 0

        self.last_angle_text = (
            f"Knee {angle:.0f}°"
        )

        return (
            self.reps["SQUAT"],
            self.stage,
            self.last_angle_text
        )

    def _bicep(self, lm):

        # Existing implementation uses right arm.
        # If right arm is not visible, use left arm.
        if visible(lm, [12, 14, 16]):

            angle = landmark_angle(
                lm, 12, 14, 16
            )
            side = "R"

        elif visible(lm, [11, 13, 15]):

            angle = landmark_angle(
                lm, 11, 13, 15
            )
            side = "L"

        else:

            return (
                self.reps["BICEP_CURL"],
                self.stage,
                "Arm landmarks low visibility"
            )

        if not np.isfinite(angle):
            return (
                self.reps["BICEP_CURL"],
                self.stage,
                "Invalid elbow angle"
            )

        if self.stage in ("WAIT", "UP"):

            self.stage = "UP"

            if angle >= BICEP_EXTENDED:
                self.bicep_extended_hits += 1
            else:
                self.bicep_extended_hits = 0

            if self.bicep_extended_hits >= BICEP_CONFIRM:
                self.stage = "EXTENDED"
                self.bicep_extended_hits = 0

        elif self.stage == "EXTENDED":

            if angle <= BICEP_CURL:
                self.bicep_curl_hits += 1
            else:
                self.bicep_curl_hits = 0

            if self.bicep_curl_hits >= BICEP_CONFIRM:

                self.reps["BICEP_CURL"] += 1
                self.stage = "UP"
                self.bicep_curl_hits = 0

        self.last_angle_text = (
            f"{side} elbow {angle:.0f}°"
        )

        return (
            self.reps["BICEP_CURL"],
            self.stage,
            self.last_angle_text
        )

    def _shoulder(self, lm):

        if not visible(
            lm,
            [11, 13, 15, 12, 14, 16]
        ):
            return (
                self.reps["SHOULDER"],
                self.stage,
                "Arm landmarks low visibility"
            )

        left = landmark_angle(
            lm, 11, 13, 15
        )
        right = landmark_angle(
            lm, 12, 14, 16
        )

        average = (left + right) * 0.5

        if self.stage in ("WAIT", "DOWN"):

            self.stage = "DOWN"

            if average >= SHOULDER_UP:
                self.shoulder_up_hits += 1
            else:
                self.shoulder_up_hits = 0

            if self.shoulder_up_hits >= SHOULDER_CONFIRM:
                self.stage = "UP"
                self.shoulder_up_hits = 0

        elif self.stage == "UP":

            if average <= SHOULDER_DOWN:
                self.shoulder_down_hits += 1
            else:
                self.shoulder_down_hits = 0

            if self.shoulder_down_hits >= SHOULDER_CONFIRM:

                self.reps["SHOULDER"] += 1
                self.stage = "DOWN"
                self.shoulder_down_hits = 0

        self.last_angle_text = (
            f"L {left:.0f}° R {right:.0f}°"
        )

        return (
            self.reps["SHOULDER"],
            self.stage,
            self.last_angle_text
        )

    def _abs(self, lm):

        if not visible(
            lm,
            [11, 12, 23, 24]
        ):
            return (
                self.reps["ABS"],
                self.stage,
                "Torso landmarks low visibility"
            )

        angle = torso_angle(lm)

        if not np.isfinite(angle):
            return (
                self.reps["ABS"],
                self.stage,
                "Invalid torso angle"
            )

        if self.stage in ("WAIT", "CENTER"):

            self.stage = "CENTER"

            if angle >= ABS_BEND:
                self.abs_bend_hits += 1
            else:
                self.abs_bend_hits = 0

            if self.abs_bend_hits >= ABS_CONFIRM:
                self.stage = "BENDING"
                self.abs_bend_hits = 0

        elif self.stage == "BENDING":

            if angle <= ABS_CENTER:
                self.abs_center_hits += 1
            else:
                self.abs_center_hits = 0

            if self.abs_center_hits >= ABS_CONFIRM:

                self.reps["ABS"] += 1
                self.stage = "CENTER"
                self.abs_center_hits = 0

        self.last_angle_text = (
            f"Torso {angle:.0f}°"
        )

        return (
            self.reps["ABS"],
            self.stage,
            self.last_angle_text
        )

    def _tricep(self, lm):

        if not visible(
            lm,
            [11, 13, 15, 12, 14, 16]
        ):
            return (
                self.reps["TRICEP"],
                self.stage,
                "Arm landmarks low visibility"
            )

        left = landmark_angle(
            lm, 11, 13, 15
        )
        right = landmark_angle(
            lm, 12, 14, 16
        )

        average = (left + right) * 0.5
        difference = abs(left - right)

        synchronized = (
            difference <= TRICEP_MAX_ASYMMETRY
        )

        flexed = (
            average <= TRICEP_FLEX
            and synchronized
        )

        extended = (
            average >= TRICEP_EXTEND
            and synchronized
        )

        if not self.tricep_initialized:

            if extended:
                self.tricep_initialized = True
                self.stage = "EXTENDED"

            elif flexed:
                self.tricep_initialized = True
                self.stage = "FLEXED"

        elif self.stage == "EXTENDED":

            if flexed:
                self.tricep_flex_hits += 1
            else:
                self.tricep_flex_hits = 0

            if self.tricep_flex_hits >= TRICEP_CONFIRM:

                self.stage = "FLEXED"
                self.tricep_flex_hits = 0

        elif self.stage == "FLEXED":

            if extended:
                self.tricep_extend_hits += 1
            else:
                self.tricep_extend_hits = 0

            if self.tricep_extend_hits >= TRICEP_CONFIRM:

                self.reps["TRICEP"] += 1
                self.stage = "EXTENDED"
                self.tricep_extend_hits = 0

        self.last_angle_text = (
            f"L {left:.0f}° R {right:.0f}° "
            f"Δ {difference:.0f}°"
        )

        return (
            self.reps["TRICEP"],
            self.stage,
            self.last_angle_text
        )


# ============================================================
# FORM QUALITY
#
# A form sample is collected only during the active rep.
# When the counter increments, the samples are evaluated.
#
# This is deliberately separate from rep counting.
# ============================================================

class FormQuality:

    def __init__(self):
        self.reset_all()

    def reset_all(self):

        self.exercise = None

        self.good = 0
        self.partial = 0
        self.poor = 0

        self.effective = 0.0

        self.last_quality = "WAIT"
        self.last_score = 0.0
        self.last_reason = "Waiting for a completed rep"

        self.values = []
        self.secondary = []
        self.left = []
        self.right = []
        self.torso = []

        self.valid_frames = 0
        self.invalid_frames = 0

    def set_exercise(self, exercise):

        if self.exercise != exercise:

            self.exercise = exercise

            # A new exercise starts a fresh rep trajectory.
            self.clear_rep()

    def clear_rep(self):

        self.values.clear()
        self.secondary.clear()
        self.left.clear()
        self.right.clear()
        self.torso.clear()

        self.valid_frames = 0
        self.invalid_frames = 0

    def add(self, exercise, lm):

        self.set_exercise(exercise)

        if not pose_is_usable(lm):

            self.invalid_frames += 1
            return

        if exercise == "SQUAT":

            if not visible(
                lm,
                [11, 12, 23, 24, 25, 27]
            ):
                self.invalid_frames += 1
                return

            knee = landmark_angle(
                lm, 23, 25, 27
            )

            trunk = torso_angle(lm)

            if (
                np.isfinite(knee)
                and
                np.isfinite(trunk)
            ):

                self.values.append(knee)
                self.torso.append(trunk)
                self.valid_frames += 1

            else:
                self.invalid_frames += 1

        elif exercise == "BICEP_CURL":

            if visible(
                lm,
                [12, 14, 16]
            ):

                angle = landmark_angle(
                    lm, 12, 14, 16
                )

            elif visible(
                lm,
                [11, 13, 15]
            ):

                angle = landmark_angle(
                    lm, 11, 13, 15
                )

            else:

                self.invalid_frames += 1
                return

            if np.isfinite(angle):
                self.values.append(angle)
                self.valid_frames += 1
            else:
                self.invalid_frames += 1

        elif exercise == "SHOULDER":

            if not visible(
                lm,
                [11, 13, 15, 12, 14, 16]
            ):
                self.invalid_frames += 1
                return

            left = landmark_angle(
                lm, 11, 13, 15
            )
            right = landmark_angle(
                lm, 12, 14, 16
            )

            average = (left + right) * 0.5
            difference = abs(left - right)

            if (
                np.isfinite(left)
                and
                np.isfinite(right)
            ):

                self.values.append(average)
                self.left.append(left)
                self.right.append(right)
                self.secondary.append(difference)
                self.valid_frames += 1

            else:
                self.invalid_frames += 1

        elif exercise == "ABS":

            if not visible(
                lm,
                [11, 12, 23, 24]
            ):
                self.invalid_frames += 1
                return

            angle = torso_angle(lm)

            if np.isfinite(angle):
                self.values.append(angle)
                self.valid_frames += 1
            else:
                self.invalid_frames += 1

        elif exercise == "TRICEP":

            if not visible(
                lm,
                [11, 13, 15, 12, 14, 16]
            ):
                self.invalid_frames += 1
                return

            left = landmark_angle(
                lm, 11, 13, 15
            )
            right = landmark_angle(
                lm, 12, 14, 16
            )

            average = (left + right) * 0.5
            difference = abs(left - right)

            if (
                np.isfinite(left)
                and
                np.isfinite(right)
            ):

                self.values.append(average)
                self.left.append(left)
                self.right.append(right)
                self.secondary.append(difference)
                self.valid_frames += 1

            else:
                self.invalid_frames += 1

    @staticmethod
    def percentile(values, q):

        if not values:
            return np.nan

        return float(
            np.percentile(
                np.asarray(values),
                q
            )
        )

    def finish_rep(self):

        n = self.valid_frames

        # Never confidently classify a rep with too little data.
        if n < 6:

            quality = "POOR"
            score = 0.0
            reason = (
                f"Too little reliable pose data ({n} frames)"
            )

            self._store(
                quality,
                score,
                reason
            )

            return quality, score, reason

        if self.exercise == "SQUAT":

            return self._squat()

        if self.exercise == "BICEP_CURL":

            return self._bicep()

        if self.exercise == "SHOULDER":

            return self._shoulder()

        if self.exercise == "ABS":

            return self._abs()

        if self.exercise == "TRICEP":

            return self._tricep()

        quality = "POOR"
        score = 0.0
        reason = "No form evaluator for this exercise"

        self._store(
            quality,
            score,
            reason
        )

        return quality, score, reason

    def _squat(self):

        # Low percentile = deepest point.
        depth = self.percentile(
            self.values,
            10
        )

        # High percentile = most upright / extension.
        extension = self.percentile(
            self.values,
            90
        )

        torso_peak = self.percentile(
            self.torso,
            90
        )

        # GOOD:
        #   genuinely deep squat
        #   reasonable torso posture
        #   reaches the upright side
        if (
            depth <= SQUAT_GOOD_DEPTH
            and
            torso_peak <= SQUAT_GOOD_TORSO
            and
            extension >= SQUAT_UP
        ):

            quality = "GOOD"
            score = 100.0
            reason = (
                f"Depth {depth:.0f}°, "
                f"torso {torso_peak:.0f}°"
            )

        # PARTIAL:
        #   movement is real, but depth or posture is not enough
        elif (
            depth <= SQUAT_PARTIAL_DEPTH
            and
            torso_peak <= SQUAT_PARTIAL_TORSO
        ):

            quality = "PARTIAL"
            score = 50.0
            reason = (
                f"Partial depth {depth:.0f}°, "
                f"torso {torso_peak:.0f}°"
            )

        else:

            quality = "POOR"
            score = 0.0
            reason = (
                f"Poor depth/posture: "
                f"depth {depth:.0f}°, "
                f"torso {torso_peak:.0f}°"
            )

        self._store(
            quality,
            score,
            reason
        )

        return quality, score, reason

    def _bicep(self):

        curl = self.percentile(
            self.values,
            10
        )

        extension = self.percentile(
            self.values,
            90
        )

        full_curl = (
            curl <= BICEP_GOOD_FLEX
        )

        partial_curl = (
            curl <= BICEP_PARTIAL_FLEX
        )

        full_extension = (
            extension >= BICEP_GOOD_EXTEND
        )

        partial_extension = (
            extension >= BICEP_PARTIAL_EXTEND
        )

        if full_curl and full_extension:

            quality = "GOOD"
            score = 100.0
            reason = (
                f"Full curl/extension "
                f"({curl:.0f}° - {extension:.0f}°)"
            )

        elif partial_curl and partial_extension:

            quality = "PARTIAL"
            score = 50.0
            reason = (
                f"Partial ROM "
                f"({curl:.0f}° - {extension:.0f}°)"
            )

        else:

            quality = "POOR"
            score = 0.0
            reason = (
                f"Incomplete ROM "
                f"({curl:.0f}° - {extension:.0f}°)"
            )

        self._store(
            quality,
            score,
            reason
        )

        return quality, score, reason

    def _shoulder(self):

        low = self.percentile(
            self.values,
            10
        )

        high = self.percentile(
            self.values,
            90
        )

        asymmetry = (
            self.percentile(
                self.secondary,
                90
            )
            if self.secondary
            else 999
        )

        full_range = (
            low <= SHOULDER_GOOD_LOW
            and
            high >= SHOULDER_GOOD_HIGH
        )

        partial_range = (
            low <= SHOULDER_PARTIAL_LOW
            and
            high >= SHOULDER_PARTIAL_HIGH
        )

        if (
            full_range
            and
            asymmetry <= SHOULDER_GOOD_ASYMMETRY
        ):

            quality = "GOOD"
            score = 100.0
            reason = (
                f"Full ROM, symmetry Δ{asymmetry:.0f}°"
            )

        elif (
            partial_range
            and
            asymmetry <= SHOULDER_PARTIAL_ASYMMETRY
        ):

            quality = "PARTIAL"
            score = 50.0
            reason = (
                f"Partial ROM / symmetry Δ{asymmetry:.0f}°"
            )

        else:

            quality = "POOR"
            score = 0.0
            reason = (
                f"Poor ROM/symmetry Δ{asymmetry:.0f}°"
            )

        self._store(
            quality,
            score,
            reason
        )

        return quality, score, reason

    def _abs(self):

        peak = self.percentile(
            self.values,
            90
        )

        if peak >= ABS_GOOD_BEND:

            quality = "GOOD"
            score = 100.0
            reason = (
                f"Good bend {peak:.0f}°"
            )

        elif peak >= ABS_PARTIAL_BEND:

            quality = "PARTIAL"
            score = 50.0
            reason = (
                f"Partial bend {peak:.0f}°"
            )

        else:

            quality = "POOR"
            score = 0.0
            reason = (
                f"Insufficient bend {peak:.0f}°"
            )

        self._store(
            quality,
            score,
            reason
        )

        return quality, score, reason

    def _tricep(self):

        flex = self.percentile(
            self.values,
            10
        )

        extension = self.percentile(
            self.values,
            90
        )

        asymmetry = (
            self.percentile(
                self.secondary,
                90
            )
            if self.secondary
            else 999
        )

        if (
            flex <= TRICEP_GOOD_FLEX
            and
            extension >= TRICEP_GOOD_EXTEND
            and
            asymmetry <= TRICEP_GOOD_ASYMMETRY
        ):

            quality = "GOOD"
            score = 100.0
            reason = (
                f"Full ROM, Δ{asymmetry:.0f}°"
            )

        elif (
            flex <= TRICEP_PARTIAL_FLEX
            and
            extension >= TRICEP_PARTIAL_EXTEND
            and
            asymmetry <= TRICEP_PARTIAL_ASYMMETRY
        ):

            quality = "PARTIAL"
            score = 50.0
            reason = (
                f"Partial ROM / Δ{asymmetry:.0f}°"
            )

        else:

            quality = "POOR"
            score = 0.0
            reason = (
                f"Poor ROM/symmetry Δ{asymmetry:.0f}°"
            )

        self._store(
            quality,
            score,
            reason
        )

        return quality, score, reason

    def _store(self, quality, score, reason):

        if quality == "GOOD":

            self.good += 1
            self.effective += 1.0

        elif quality == "PARTIAL":

            self.partial += 1
            self.effective += 0.5

        else:

            self.poor += 1

        self.last_quality = quality
        self.last_score = score
        self.last_reason = reason

        self.clear_rep()


# ============================================================
# RECOGNITION ENGINE
# ============================================================

class RecognitionEngine:

    def __init__(self, model):

        self.model = model

        self.buffer = deque(
            maxlen=WINDOW_SIZE
        )

        self.prob_history = deque(
            maxlen=PROBABILITY_HISTORY
        )

        self.stable = None
        self.confidence = 0.0

        self.pending = None
        self.pending_hits = 0

        self.other_hits = 0

        self.inference_count = 0
        self.last_inference_ms = 0.0

    def reset(self):

        self.buffer.clear()
        self.prob_history.clear()

        self.stable = None
        self.confidence = 0.0

        self.pending = None
        self.pending_hits = 0

        self.other_hits = 0

        self.inference_count = 0
        self.last_inference_ms = 0.0

    def add_frame(self, features):

        self.buffer.append(features)

    def ready(self):

        return len(self.buffer) >= WINDOW_SIZE

    def infer(self):

        if not self.ready():
            return False

        # deque -> ndarray only when inference is actually needed.
        window = np.asarray(
            self.buffer,
            dtype=np.float32
        )

        indices = np.linspace(
            0,
            WINDOW_SIZE - 1,
            NUM_FRAMES
        ).astype(np.int32)

        sequence = np.take(
            window,
            indices,
            axis=0
        )

        model_input = sequence[
            np.newaxis,
            ...
        ]

        start = time.perf_counter()

        # Direct model call has less Python overhead than predict().
        output = self.model(
            model_input,
            training=False
        )

        probabilities = np.asarray(
            output
        )[0]

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        self.last_inference_ms = elapsed
        self.inference_count += 1

        self.prob_history.append(
            probabilities
        )

        avg = np.mean(
            np.asarray(
                self.prob_history
            ),
            axis=0
        )

        best = int(
            np.argmax(avg)
        )

        confidence = float(
            avg[best]
        )

        if best == 7:

            if confidence >= OTHER_THRESHOLD:
                self.other_hits += 1
            else:
                self.other_hits = 0

            if self.other_hits >= OTHER_REQUIRED_COUNT:

                self._commit(
                    "OTHER",
                    confidence
                )

            return True

        self.other_hits = 0

        candidate = CLASS_NAMES[
            best
        ].upper()

        # Initial result.
        if self.stable is None:

            self._commit(
                candidate,
                confidence
            )

            return True

        # Same result: update confidence.
        if candidate == self.stable:

            self.confidence = float(
                avg[best]
            )

            self.pending = None
            self.pending_hits = 0

            return True

        # Require several consecutive inference results before
        # switching exercise.
        if candidate == self.pending:

            self.pending_hits += 1

        else:

            self.pending = candidate
            self.pending_hits = 1

        if (
            self.pending_hits
            >= RECOGNITION_SWITCH_FRAMES
        ):

            self._commit(
                candidate,
                confidence
            )

            self.pending = None
            self.pending_hits = 0

        return True

    def _commit(self, name, confidence):

        self.stable = name
        self.confidence = confidence


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("BURN-EX - LOW-LATENCY FORM QUALITY V2")
    print("=" * 72)

    print("\nLoading TensorFlow model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "Model input:",
        model.input_shape
    )

    print(
        "Model output:",
        model.output_shape
    )

    # Reduce TensorFlow log noise.
    print("\nLoading MediaPipe Pose Landmarker...")

    base_options = python.BaseOptions(
        model_asset_path=POSE_MODEL
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    landmarker = (
        vision.PoseLandmarker.create_from_options(
            options
        )
    )

    print("MediaPipe VIDEO mode ready.")

    try:

        camera = LatestFrameCamera(
            CAMERA_INDEX
        )

    except Exception as e:

        landmarker.close()
        raise

    recognizer = RecognitionEngine(
        model
    )

    counter = RepCounter()
    form = FormQuality()

    frame_number = 0

    show_skeleton = DRAW_SKELETON

    last_pose = None

    last_rep = 0

    last_quality_event = (
        "Waiting for first completed rep"
    )

    last_quality_score = 0.0

    last_quality = "WAIT"

    # FPS statistics.
    fps_start = time.perf_counter()
    fps_frames = 0
    display_fps = 0.0

    last_process_ms = 0.0
    pose_ms = 0.0

    print("\nControls:")
    print("  Q = quit")
    print("  R = reset")
    print("  S = toggle skeleton")
    print()
    print("Start with SQUATS.")
    print()

    try:

        while True:

            frame = camera.read()

            if frame is None:

                time.sleep(0.002)
                continue

            loop_start = time.perf_counter()

            frame_number += 1

            h, w = frame.shape[:2]

            # ----------------------------------------------------
            # POSE
            # ----------------------------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            # VIDEO mode requires monotonically increasing
            # timestamps.
            timestamp_ms = int(
                time.monotonic() * 1000
            )

            pose_start = time.perf_counter()

            try:

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

            except Exception as e:

                result = None
                print(
                    "Pose error:",
                    e
                )

            pose_ms = (
                time.perf_counter()
                -
                pose_start
            ) * 1000.0

            landmarks = None

            if (
                result is not None
                and
                len(result.pose_landmarks) > 0
            ):

                candidate = (
                    result.pose_landmarks[0]
                )

                if pose_is_usable(candidate):

                    landmarks = candidate
                    last_pose = candidate

                    features = pose_features(
                        candidate
                    )

                    recognizer.add_frame(
                        features
                    )

                    # ------------------------------------------------
                    # RECOGNITION
                    # ------------------------------------------------

                    if (
                        frame_number
                        % RECOGNITION_EVERY_N_FRAMES
                        == 0
                    ):

                        recognizer.infer()

            # If pose is temporarily lost, do NOT insert fake
            # coordinates into the recognition sequence and do NOT
            # update the rep/form engine.
            #
            # The existing prototype inserted the last valid feature
            # vector during short pose loss; that can artificially
            # extend a movement and contaminate form classification.

            exercise = (
                recognizer.stable
                if recognizer.stable is not None
                else "COLLECTING..."
            )

            confidence = (
                recognizer.confidence
            )

            rep_count = 0
            stage = "WAIT"
            counter_text = "Waiting..."

            # ----------------------------------------------------
            # REP + FORM
            #
            # These operate at camera/pose frequency, independently
            # of the slower recognition inference.
            # ----------------------------------------------------

            if (
                landmarks is not None
                and
                exercise in SUPPORTED_FORM_EXERCISES
            ):

                counter.set_exercise(
                    exercise
                )

                # Add the current pose to the current rep BEFORE
                # checking whether the rep has just completed.
                form.add(
                    exercise,
                    landmarks
                )

                rep_count, stage, counter_text = (
                    counter.update(
                        exercise,
                        landmarks
                    )
                )

                if rep_count > last_rep:

                    (
                        quality,
                        score,
                        reason
                    ) = form.finish_rep()

                    last_quality = quality
                    last_quality_score = score

                    last_quality_event = reason

                    last_rep = rep_count

            elif exercise in (
                "PUSH_UP",
                "BACK"
            ):

                stage = "RECOGNIZED"
                counter_text = (
                    "Rep/form engine not enabled"
                )

                # Important: do not feed unsupported exercise
                # frames into the previous exercise's form buffer.
                form.clear_rep()

            else:

                stage = "WAIT"

                if landmarks is None:
                    counter_text = "Pose lost"
                else:
                    counter_text = "Recognition warming up"

                form.clear_rep()

            # ----------------------------------------------------
            # OPTIONAL SKELETON
            # ----------------------------------------------------

            if (
                show_skeleton
                and
                landmarks is not None
            ):

                draw_skeleton(
                    frame,
                    landmarks
                )

            # ----------------------------------------------------
            # FORM SCORE
            # ----------------------------------------------------

            quality_total = (
                form.good
                +
                form.partial
                +
                form.poor
            )

            if quality_total:

                form_score = (
                    (
                        form.good
                        +
                        0.5 * form.partial
                    )
                    /
                    quality_total
                    *
                    100.0
                )

            else:

                form_score = 0.0

            # ----------------------------------------------------
            # FPS
            # ----------------------------------------------------

            fps_frames += 1

            elapsed_fps = (
                time.perf_counter()
                -
                fps_start
            )

            if elapsed_fps >= 1.0:

                display_fps = (
                    fps_frames
                    /
                    elapsed_fps
                )

                fps_frames = 0
                fps_start = time.perf_counter()

            last_process_ms = (
                time.perf_counter()
                -
                loop_start
            ) * 1000.0

            # ----------------------------------------------------
            # UI
            # ----------------------------------------------------

            cv2.rectangle(
                frame,
                (8, 8),
                (632, 300),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"EXERCISE: {exercise}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"REPS: {rep_count}",
                (20, 97),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"STAGE: {stage}",
                (190, 97),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"LAST FORM: {last_quality}",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Good {form.good}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                1
            )

            cv2.putText(
                frame,
                f"Partial {form.partial}",
                (120, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 200, 255),
                1
            )

            cv2.putText(
                frame,
                f"Poor {form.poor}",
                (245, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 100, 255),
                1
            )

            cv2.putText(
                frame,
                f"Effective: {form.effective:.1f}",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Form score: {form_score:.0f}%",
                (190, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Why: {last_quality_event[:68]}",
                (20, 218),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (220, 220, 220),
                1
            )

            cv2.putText(
                frame,
                counter_text[:70],
                (20, 242),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"FPS {display_fps:.1f} | "
                f"Loop {last_process_ms:.1f}ms | "
                f"Pose {pose_ms:.1f}ms",
                (20, 268),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (200, 200, 200),
                1
            )

            cv2.putText(
                frame,
                f"AI {recognizer.last_inference_ms:.1f}ms "
                f"(every {RECOGNITION_EVERY_N_FRAMES} frames)",
                (20, 289),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (200, 200, 200),
                1
            )

            cv2.imshow(
                "BURN-EX FORM QUALITY V2",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            if key == ord("s"):

                show_skeleton = (
                    not show_skeleton
                )

            if key == ord("r"):

                recognizer.reset()
                counter.reset()
                form.reset_all()

                last_rep = 0
                last_quality = "WAIT"
                last_quality_score = 0.0

                last_quality_event = (
                    "Session reset"
                )

                print(
                    "\nSession reset."
                )

    finally:

        camera.stop()
        cv2.destroyAllWindows()
        landmarker.close()

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 72)
    print("BURN-EX - FINAL FORM REPORT")
    print("=" * 72)

    print(
        "Exercise:",
        form.exercise
    )

    print(
        "Good:",
        form.good
    )

    print(
        "Partial:",
        form.partial
    )

    print(
        "Poor:",
        form.poor
    )

    print(
        "Effective:",
        f"{form.effective:.1f}"
    )

    print(
        "Last form:",
        form.last_quality
    )

    print(
        "Last reason:",
        form.last_reason
    )

    print("=" * 72)


if __name__ == "__main__":
    main()