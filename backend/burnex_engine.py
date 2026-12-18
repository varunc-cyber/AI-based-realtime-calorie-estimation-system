import cv2
import numpy as np
import tensorflow as tf

class CompatibleDense(tf.keras.layers.Dense):
    def __init__(self, *args, quantization_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        
import mediapipe as mp
import math
import time

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# BURN-EX
# MODEL 2 EXERCISE RECOGNITION + 5 WORKING REP COUNTERS
# ============================================================

MODEL_PATH = "models/burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"
# LIVE TEST SETTINGS
# User enters body weight when the program starts.
BODY_WEIGHT_KG = None

# ============================================================
# MET VALUES FOR CALORIE ESTIMATION
# ============================================================
# Calories are calculated using the standard MET equation:
# kcal = MET * 3.5 * body_weight_kg / 200 * duration_minutes
MET_VALUES = {
    "SQUAT": {"low": 3.5, "moderate": 5.0, "high": 6.0},
    "BICEP_CURL": {"low": 3.0, "moderate": 3.5, "high": 4.5},
    "SHOULDER": {"low": 3.0, "moderate": 3.5, "high": 4.5},
    "ABS": {"low": 3.5, "moderate": 4.5, "high": 6.0},
    "TRICEP": {"low": 3.0, "moderate": 3.5, "high": 4.5},
}

NUM_FRAMES = 30
NUM_FEATURES = 132
WINDOW_SIZE = 90

SMOOTHING_SIZE = 5
OTHER_THRESHOLD = 0.65
OTHER_REQUIRED_COUNT = 4

# Recognition stability settings.
# These reduce class flickering while keeping response reasonably fast.
RECOGNITION_CONFIDENCE_THRESHOLD = 0.55
RECOGNITION_MARGIN_THRESHOLD = 0.08
RECOGNITION_CONFIRMATIONS = 2
RECOGNITION_HISTORY_SIZE = 5
RECOGNITION_SWITCH_CONFIRMATIONS = 2
POSE_QUALITY_THRESHOLD = 0.45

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
    (28, 30), (28, 32),

    (29, 31), (30, 32)
]


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("BURN-EX - REAL-TIME EXERCISE + REP COUNTER + MET CALORIES")
print("=" * 70)

print("\nLoading TensorFlow model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded.")
print("Input :", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# MEDIAPIPE
# ============================================================

print("\nLoading MediaPipe...")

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

landmarker = vision.PoseLandmarker.create_from_options(options)

print("MediaPipe ready.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_angle(a, b, c):
    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0])
        -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


def calculate_torso_angle(ls, rs, lh, rh):
    sx = (ls.x + rs.x) / 2.0
    sy = (ls.y + rs.y) / 2.0

    hx = (lh.x + rh.x) / 2.0
    hy = (lh.y + rh.y) / 2.0

    return math.degrees(
        math.atan2(sx - hx, -(sy - hy))
    )


def draw_skeleton(frame, landmarks):
    h, w, _ = frame.shape

    for start_idx, end_idx in POSE_CONNECTIONS:
        start = landmarks[start_idx]
        end = landmarks[end_idx]

        x1 = int(start.x * w)
        y1 = int(start.y * h)
        x2 = int(end.x * w)
        y2 = int(end.y * h)

        if (
            0 <= x1 < w and
            0 <= y1 < h and
            0 <= x2 < w and
            0 <= y2 < h
        ):
            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

    for landmark in landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)

        if 0 <= x < w and 0 <= y < h:
            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )


# ============================================================
# COUNTER STATE
#
# IMPORTANT:
# The rep logic below follows the five uploaded working
# counter files. Only the camera/model integration is combined.
# ============================================================

class CounterState:

    def __init__(self):
        self.reset()

    def reset(self):
        # ---------------- SQUAT ----------------
        self.squat_rep = 0
        self.squat_stage = "UP"
        self.squat_down_counter = 0
        self.squat_up_counter = 0
        self.squat_last_rep_time = 0
        self.squat_smoothed_angle = None

        # ---------------- BICEP ----------------
        self.bicep_rep = 0
        self.bicep_stage = "DOWN"
        self.bicep_down_counter = 0
        self.bicep_up_counter = 0
        self.bicep_last_rep_time = 0.0
        self.bicep_smoothed_angle = None

        # ---------------- SHOULDER ----------------
        self.shoulder_rep = 0
        self.shoulder_stage = "DOWN"
        self.shoulder_last_rep_time = 0
        self.shoulder_left_smooth = None
        self.shoulder_right_smooth = None

        # ---------------- ABS ----------------
        self.abs_rep = 0
        self.abs_stage = "CENTER"
        self.abs_bend_counter = 0
        self.abs_center_counter = 0
        self.abs_angle_history = deque(maxlen=2)

        # ---------------- TRICEP ----------------
        self.tricep_rep = 0
        self.tricep_stage = "WAIT"
        self.tricep_left_angle = 0.0
        self.tricep_right_angle = 0.0
        self.tricep_average_angle = 0.0
        self.tricep_raw_average = 0.0
        self.tricep_arm_difference = 0.0
        self.tricep_angle_history = deque(maxlen=3)
        self.tricep_flex_counter = 0
        self.tricep_extend_counter = 0
        self.tricep_initialized = False


counter = CounterState()


# ============================================================
# EXACT SETTINGS FROM WORKING COUNTERS
# ============================================================

# ---------------- SQUAT ----------------
SQUAT_DOWN_ANGLE = 135
SQUAT_UP_ANGLE = 160
SQUAT_CONFIRM_FRAMES = 2
SQUAT_REP_COOLDOWN = 0.5
SQUAT_ALPHA = 0.35

# ---------------- BICEP ----------------
# Rep-counting thresholds.  A curl starts from an extended elbow and
# completes when the elbow becomes clearly flexed.
BICEP_DOWN_ANGLE = 155
BICEP_UP_ANGLE = 75
BICEP_CONFIRM_FRAMES = 3
BICEP_REP_COOLDOWN = 0.45
BICEP_ALPHA = 0.35

# Recognition-gating thresholds.  The classifier sometimes predicts
# BICEP_CURL while the person is simply standing with both arms straight.
# These checks use the pose geometry to reject that false positive.
BICEP_RECOG_REST_ANGLE = 165.0
BICEP_RECOG_FLEX_ANGLE = 155.0
BICEP_RECOG_STRONG_FLEX_ANGLE = 145.0
BICEP_RECOG_MIN_ROM = 15.0
BICEP_RECOG_STRONG_ROM = 25.0
BICEP_RECOG_PROB_BOOST = 0.08
BICEP_RECOG_PROB_SUPPRESS = 0.08

# ---------------- SHOULDER ----------------
SHOULDER_UP_ANGLE = 100
SHOULDER_DOWN_ANGLE = 70
SHOULDER_REP_COOLDOWN = 0.4
SHOULDER_ALPHA = 0.60

# ---------------- ABS ----------------
ABS_BEND_ANGLE = 15
ABS_CENTER_ANGLE = 8
ABS_CONFIRM_FRAMES = 2

# ---------------- TRICEP ----------------
TRICEP_FLEX_THRESHOLD = 100
TRICEP_EXTEND_THRESHOLD = 130
TRICEP_MAX_ARM_DIFFERENCE = 40
TRICEP_CONFIRM_FRAMES = 1


# ============================================================
# COUNTER FUNCTIONS
# ============================================================

def update_squat(landmarks, w, h):
    hip = landmarks[23]
    knee = landmarks[25]
    ankle = landmarks[27]

    angle = calculate_angle(
        (int(hip.x * w), int(hip.y * h)),
        (int(knee.x * w), int(knee.y * h)),
        (int(ankle.x * w), int(ankle.y * h))
    )

    if counter.squat_smoothed_angle is None:
        counter.squat_smoothed_angle = angle
    else:
        counter.squat_smoothed_angle = (
            SQUAT_ALPHA * angle +
            (1 - SQUAT_ALPHA) * counter.squat_smoothed_angle
        )

    angle = counter.squat_smoothed_angle
    now = time.time()

    if counter.squat_stage == "UP":

        counter.squat_up_counter = 0

        if angle < SQUAT_DOWN_ANGLE:
            counter.squat_down_counter += 1
        else:
            counter.squat_down_counter = 0

        if counter.squat_down_counter >= SQUAT_CONFIRM_FRAMES:
            counter.squat_stage = "DOWN"
            counter.squat_down_counter = 0

    elif counter.squat_stage == "DOWN":

        counter.squat_down_counter = 0

        if angle > SQUAT_UP_ANGLE:
            counter.squat_up_counter += 1
        else:
            counter.squat_up_counter = 0

        if counter.squat_up_counter >= SQUAT_CONFIRM_FRAMES:

            if now - counter.squat_last_rep_time >= SQUAT_REP_COOLDOWN:
                counter.squat_rep += 1
                counter.squat_last_rep_time = now

            counter.squat_stage = "UP"
            counter.squat_up_counter = 0

    return counter.squat_rep, counter.squat_stage, f"Knee: {angle:.1f}"


def update_bicep(landmarks, w, h):
    """Robust bicep-curl counter using both elbows.

    We use the more-flexed arm (minimum elbow angle) so the user can
    perform the curl with either arm or both arms together.  Smoothing,
    confirmation frames and a short cooldown prevent noise from creating
    false repetitions.
    """

    left_angle = calculate_angle(
        (int(landmarks[11].x * w), int(landmarks[11].y * h)),
        (int(landmarks[13].x * w), int(landmarks[13].y * h)),
        (int(landmarks[15].x * w), int(landmarks[15].y * h))
    )

    right_angle = calculate_angle(
        (int(landmarks[12].x * w), int(landmarks[12].y * h)),
        (int(landmarks[14].x * w), int(landmarks[14].y * h)),
        (int(landmarks[16].x * w), int(landmarks[16].y * h))
    )

    # More-flexed arm drives the rep state.
    raw_angle = min(left_angle, right_angle)

    if counter.bicep_smoothed_angle is None:
        counter.bicep_smoothed_angle = raw_angle
    else:
        counter.bicep_smoothed_angle = (
            BICEP_ALPHA * raw_angle
            + (1.0 - BICEP_ALPHA) * counter.bicep_smoothed_angle
        )

    angle = counter.bicep_smoothed_angle
    now = time.time()

    if counter.bicep_stage == "DOWN":
        counter.bicep_up_counter = 0

        if angle <= BICEP_UP_ANGLE:
            counter.bicep_up_counter += 1
        else:
            counter.bicep_up_counter = 0

        if counter.bicep_up_counter >= BICEP_CONFIRM_FRAMES:
            counter.bicep_stage = "UP"
            counter.bicep_up_counter = 0

    elif counter.bicep_stage == "UP":
        counter.bicep_down_counter = 0

        if angle >= BICEP_DOWN_ANGLE:
            counter.bicep_down_counter += 1
        else:
            counter.bicep_down_counter = 0

        if counter.bicep_down_counter >= BICEP_CONFIRM_FRAMES:
            if now - counter.bicep_last_rep_time >= BICEP_REP_COOLDOWN:
                counter.bicep_rep += 1
                counter.bicep_last_rep_time = now

            counter.bicep_stage = "DOWN"
            counter.bicep_down_counter = 0

    return (
        counter.bicep_rep,
        counter.bicep_stage,
        f"L:{left_angle:.0f} R:{right_angle:.0f}"
    )


def update_shoulder(landmarks, w, h):
    # Exact working shoulder logic.
    # Rep detection uses RAW average angle.
    # Smoothing is only for display.

    left_raw = calculate_angle(
        (int(landmarks[11].x * w), int(landmarks[11].y * h)),
        (int(landmarks[13].x * w), int(landmarks[13].y * h)),
        (int(landmarks[15].x * w), int(landmarks[15].y * h))
    )

    right_raw = calculate_angle(
        (int(landmarks[12].x * w), int(landmarks[12].y * h)),
        (int(landmarks[14].x * w), int(landmarks[14].y * h)),
        (int(landmarks[16].x * w), int(landmarks[16].y * h))
    )

    raw_average = (left_raw + right_raw) / 2.0

    if counter.shoulder_left_smooth is None:
        counter.shoulder_left_smooth = left_raw
    else:
        counter.shoulder_left_smooth = (
            SHOULDER_ALPHA * left_raw +
            (1 - SHOULDER_ALPHA) * counter.shoulder_left_smooth
        )

    if counter.shoulder_right_smooth is None:
        counter.shoulder_right_smooth = right_raw
    else:
        counter.shoulder_right_smooth = (
            SHOULDER_ALPHA * right_raw +
            (1 - SHOULDER_ALPHA) * counter.shoulder_right_smooth
        )

    left_display = counter.shoulder_left_smooth
    right_display = counter.shoulder_right_smooth
    average_display = (left_display + right_display) / 2.0

    now = time.time()

    # DOWN -> UP
    if counter.shoulder_stage == "DOWN":

        if raw_average >= SHOULDER_UP_ANGLE:
            counter.shoulder_stage = "UP"

    # UP -> DOWN = one rep
    elif counter.shoulder_stage == "UP":

        if raw_average <= SHOULDER_DOWN_ANGLE:

            if (
                now - counter.shoulder_last_rep_time
                >= SHOULDER_REP_COOLDOWN
            ):
                counter.shoulder_rep += 1
                counter.shoulder_last_rep_time = now

            counter.shoulder_stage = "DOWN"

    return (
        counter.shoulder_rep,
        counter.shoulder_stage,
        f"L:{left_display:.0f} R:{right_display:.0f}"
    )


def update_abs(landmarks):
    raw_angle = calculate_torso_angle(
        landmarks[11],
        landmarks[12],
        landmarks[23],
        landmarks[24]
    )

    counter.abs_angle_history.append(raw_angle)

    smooth_angle = (
        sum(counter.abs_angle_history) /
        len(counter.abs_angle_history)
    )

    # CENTER -> BENDING
    if counter.abs_stage == "CENTER":

        if abs(smooth_angle) >= ABS_BEND_ANGLE:
            counter.abs_bend_counter += 1
        else:
            counter.abs_bend_counter = 0

        if counter.abs_bend_counter >= ABS_CONFIRM_FRAMES:
            counter.abs_stage = "BENDING"
            counter.abs_center_counter = 0
            counter.abs_bend_counter = 0

    # BENDING -> CENTER = one rep
    elif counter.abs_stage == "BENDING":

        if abs(smooth_angle) <= ABS_CENTER_ANGLE:
            counter.abs_center_counter += 1
        else:
            counter.abs_center_counter = 0

        if counter.abs_center_counter >= ABS_CONFIRM_FRAMES:
            counter.abs_rep += 1
            counter.abs_stage = "CENTER"
            counter.abs_center_counter = 0

    side = "CENTER"

    if smooth_angle > ABS_BEND_ANGLE:
        side = "RIGHT"
    elif smooth_angle < -ABS_BEND_ANGLE:
        side = "LEFT"

    return (
        counter.abs_rep,
        counter.abs_stage,
        f"Torso: {smooth_angle:.1f} {side}"
    )


def update_tricep(landmarks, w, h):
    # Exact working tricep logic:
    # both arms must be reasonably synchronized.

    left_angle = calculate_angle(
        (int(landmarks[11].x * w), int(landmarks[11].y * h)),
        (int(landmarks[13].x * w), int(landmarks[13].y * h)),
        (int(landmarks[15].x * w), int(landmarks[15].y * h))
    )

    right_angle = calculate_angle(
        (int(landmarks[12].x * w), int(landmarks[12].y * h)),
        (int(landmarks[14].x * w), int(landmarks[14].y * h)),
        (int(landmarks[16].x * w), int(landmarks[16].y * h))
    )

    raw_average = (left_angle + right_angle) / 2.0
    difference = abs(left_angle - right_angle)

    counter.tricep_angle_history.append(raw_average)

    average_angle = (
        sum(counter.tricep_angle_history) /
        len(counter.tricep_angle_history)
    )

    synchronized = difference <= TRICEP_MAX_ARM_DIFFERENCE

    is_flexed = (
        average_angle <= TRICEP_FLEX_THRESHOLD
        and synchronized
    )

    is_extended = (
        average_angle >= TRICEP_EXTEND_THRESHOLD
        and synchronized
    )

    # Initial state
    if not counter.tricep_initialized:

        if is_extended:
            counter.tricep_stage = "EXTENDED"
            counter.tricep_initialized = True

        elif is_flexed:
            counter.tricep_stage = "FLEXED"
            counter.tricep_initialized = True

    # EXTENDED -> FLEXED
    if counter.tricep_initialized and counter.tricep_stage == "EXTENDED":

        counter.tricep_extend_counter = 0

        if is_flexed:
            counter.tricep_flex_counter += 1
        else:
            counter.tricep_flex_counter = 0

        if counter.tricep_flex_counter >= TRICEP_CONFIRM_FRAMES:
            counter.tricep_stage = "FLEXED"
            counter.tricep_flex_counter = 0

    # FLEXED -> EXTENDED = one rep
    elif counter.tricep_initialized and counter.tricep_stage == "FLEXED":

        counter.tricep_flex_counter = 0

        if is_extended:
            counter.tricep_extend_counter += 1
        else:
            counter.tricep_extend_counter = 0

        if counter.tricep_extend_counter >= TRICEP_CONFIRM_FRAMES:
            counter.tricep_rep += 1
            counter.tricep_stage = "EXTENDED"
            counter.tricep_extend_counter = 0

    return (
        counter.tricep_rep,
        counter.tricep_stage,
        f"L:{left_angle:.0f} R:{right_angle:.0f}"
    )


# ============================================================
# DISPATCH
# ============================================================

def update_counter(exercise, landmarks, w, h):

    if exercise == "SQUAT":
        return update_squat(landmarks, w, h)

    if exercise == "BICEP_CURL":
        return update_bicep(landmarks, w, h)

    if exercise == "SHOULDER":
        return update_shoulder(landmarks, w, h)

    if exercise == "ABS":
        return update_abs(landmarks)

    if exercise == "TRICEP":
        return update_tricep(landmarks, w, h)

    return 0, "N/A", "Counter not available"


def get_current_rep(exercise):
    if exercise == "SQUAT":
        return counter.squat_rep
    if exercise == "BICEP_CURL":
        return counter.bicep_rep
    if exercise == "SHOULDER":
        return counter.shoulder_rep
    if exercise == "ABS":
        return counter.abs_rep
    if exercise == "TRICEP":
        return counter.tricep_rep
    return 0


# ============================================================

# ============================================================
# AUTOMATIC INTENSITY ESTIMATION
# ============================================================

def calculate_auto_intensity(
    exercise,
    reps_per_min,
    avg_speed_deg_s,
    peak_speed_deg_s,
    rom_deg
):
    """
    Estimate low / moderate / high intensity from live movement.

    Inputs:
      - repetitions per minute
      - average joint-angle speed
      - peak joint-angle speed
      - range of motion

    This is a project-level heuristic used only to select the
    MET reference value.
    """

    thresholds = {
        "SQUAT":      (8.0, 16.0),
        "BICEP_CURL": (10.0, 22.0),
        "SHOULDER":   (8.0, 18.0),
        "ABS":        (8.0, 18.0),
        "TRICEP":     (8.0, 18.0)
    }

    low_rpm, high_rpm = thresholds.get(
        exercise,
        (8.0, 18.0)
    )

    score = 0.0

    # Repetition-rate contribution
    if reps_per_min >= high_rpm:
        score += 2.0
    elif reps_per_min >= low_rpm:
        score += 1.0

    # Average movement-speed contribution
    if avg_speed_deg_s >= 120.0:
        score += 2.0
    elif avg_speed_deg_s >= 60.0:
        score += 1.0

    # Range-of-motion contribution
    if rom_deg >= 80.0:
        score += 1.0
    elif rom_deg >= 40.0:
        score += 0.5

    if score >= 3.0:
        return "high"

    if score >= 1.0:
        return "moderate"

    return "low"



class CalorieFeatureTracker:

    def __init__(self):
        self.reset()

    def reset(self):
        self.active_exercise = None
        self.start_time = None
        self.last_angle = None
        self.last_angle_time = None

        self.angle_sum = 0.0
        self.angle_count = 0
        self.angle_min = None
        self.angle_max = None

        self.speed_sum = 0.0
        self.speed_count = 0
        self.peak_speed = 0.0

    def start(self, exercise):
        self.reset()
        self.active_exercise = exercise
        self.start_time = time.time()

    def primary_angle(self, exercise, landmarks, w, h):

        if exercise == "SQUAT":
            return calculate_angle(
                (int(landmarks[23].x * w), int(landmarks[23].y * h)),
                (int(landmarks[25].x * w), int(landmarks[25].y * h)),
                (int(landmarks[27].x * w), int(landmarks[27].y * h))
            )

        if exercise == "BICEP_CURL":
            # Use the more-flexed arm for a one-arm or two-arm curl.
            left = calculate_angle(
                (int(landmarks[11].x * w), int(landmarks[11].y * h)),
                (int(landmarks[13].x * w), int(landmarks[13].y * h)),
                (int(landmarks[15].x * w), int(landmarks[15].y * h))
            )
            right = calculate_angle(
                (int(landmarks[12].x * w), int(landmarks[12].y * h)),
                (int(landmarks[14].x * w), int(landmarks[14].y * h)),
                (int(landmarks[16].x * w), int(landmarks[16].y * h))
            )
            return min(left, right)

        if exercise == "SHOULDER":
            left = calculate_angle(
                (int(landmarks[11].x * w), int(landmarks[11].y * h)),
                (int(landmarks[13].x * w), int(landmarks[13].y * h)),
                (int(landmarks[15].x * w), int(landmarks[15].y * h))
            )
            right = calculate_angle(
                (int(landmarks[12].x * w), int(landmarks[12].y * h)),
                (int(landmarks[14].x * w), int(landmarks[14].y * h)),
                (int(landmarks[16].x * w), int(landmarks[16].y * h))
            )
            return (left + right) / 2.0

        if exercise == "ABS":
            return abs(calculate_torso_angle(
                landmarks[11],
                landmarks[12],
                landmarks[23],
                landmarks[24]
            ))

        if exercise == "TRICEP":
            left = calculate_angle(
                (int(landmarks[11].x * w), int(landmarks[11].y * h)),
                (int(landmarks[13].x * w), int(landmarks[13].y * h)),
                (int(landmarks[15].x * w), int(landmarks[15].y * h))
            )
            right = calculate_angle(
                (int(landmarks[12].x * w), int(landmarks[12].y * h)),
                (int(landmarks[14].x * w), int(landmarks[14].y * h)),
                (int(landmarks[16].x * w), int(landmarks[16].y * h))
            )
            return (left + right) / 2.0

        return None

    def update(self, exercise, landmarks, w, h):
        if self.active_exercise != exercise:
            self.start(exercise)

        angle = self.primary_angle(
            exercise,
            landmarks,
            w,
            h
        )

        if angle is None:
            return

        now = time.time()

        self.angle_sum += angle
        self.angle_count += 1

        if self.angle_min is None:
            self.angle_min = angle
        else:
            self.angle_min = min(
                self.angle_min,
                angle
            )

        if self.angle_max is None:
            self.angle_max = angle
        else:
            self.angle_max = max(
                self.angle_max,
                angle
            )

        if (
            self.last_angle is not None
            and self.last_angle_time is not None
        ):
            dt = now - self.last_angle_time

            if dt > 0:
                speed = min(
                    abs(angle - self.last_angle) / dt,
                    1000.0
                )

                self.speed_sum += speed
                self.speed_count += 1
                self.peak_speed = max(
                    self.peak_speed,
                    speed
                )

        self.last_angle = angle
        self.last_angle_time = now

    def features(self, exercise, reps):
        if (
            self.start_time is None
            or self.angle_count == 0
        ):
            return None

        duration = max(
            time.time() - self.start_time,
            0.1
        )

        avg_angle = (
            self.angle_sum /
            self.angle_count
        )

        angle_min = (
            self.angle_min
            if self.angle_min is not None
            else avg_angle
        )

        angle_max = (
            self.angle_max
            if self.angle_max is not None
            else avg_angle
        )

        rom = max(
            angle_max - angle_min,
            0.0
        )

        avg_speed = (
            self.speed_sum /
            self.speed_count
            if self.speed_count
            else 0.0
        )

        reps_per_min = (
            reps /
            (duration / 60.0)
        )

        intensity = calculate_auto_intensity(
            exercise,
            reps_per_min,
            avg_speed,
            self.peak_speed,
            rom
        )

        met = float(
            MET_VALUES[exercise][intensity]
        )

        return {
            "exercise": exercise,
            "body_weight_kg": BODY_WEIGHT_KG,
            "duration_sec": duration,
            "intensity": intensity,
            "met_reference": met,
            "reps": reps,
            "reps_per_min": reps_per_min,
            "primary_angle_avg_deg": avg_angle,
            "primary_angle_min_deg": angle_min,
            "primary_angle_max_deg": angle_max,
            "primary_angle_rom_deg": rom,
            "avg_angle_speed_deg_s": avg_speed,
            "peak_angle_speed_deg_s": self.peak_speed,
            "movement_intensity_deg_s": avg_speed
        }


calorie_tracker = CalorieFeatureTracker()


def met_calorie_baseline(
    exercise,
    intensity,
    weight_kg,
    duration_sec
):
    """
    The ONLY calorie equation used by Burn-Ex.

    kcal =
        MET * 3.5 * body_weight_kg / 200
        * duration_minutes

    Example:
        70 kg, Bicep Curl, moderate MET 3.5,
        10 minutes:

        3.5 * 3.5 * 70 / 200 * 10
        = 42.875 kcal

    This is a standard MET-based estimate, not a direct
    physiological measurement.
    """

    if exercise not in MET_VALUES:
        return 0.0, 0.0

    met = float(
        MET_VALUES[exercise].get(
            intensity,
            MET_VALUES[exercise]["moderate"]
        )
    )

    minutes = max(
        0.0,
        float(duration_sec)
    ) / 60.0

    calories = (
        met
        * 3.5
        * float(weight_kg)
        / 200.0
        * minutes
    )

    return max(calories, 0.0), met


def calculate_live_met_calories(
    exercise,
    reps,
    weight_kg
):
    """
    Calculate the current exercise calories using MET only.

    Calories remain zero until the first valid repetition.
    After the first rep, the value is determined entirely by:
      1. body weight
      2. exercise
      3. intensity
      4. elapsed exercise duration
    """

    features = calorie_tracker.features(
        exercise,
        reps
    )

    if features is None:
        return (
            0.0,
            None,
            0.0,
            0.0
        )

    if reps < 1:
        return (
            0.0,
            features,
            0.0,
            float(features["met_reference"])
        )

    calories, met = met_calorie_baseline(
        exercise=exercise,
        intensity=features["intensity"],
        weight_kg=weight_kg,
        duration_sec=features["duration_sec"]
    )

    return (
        calories,
        features,
        calories,
        calories
    )


# ============================================================

# ============================================================
# BURN-EX WEB ENGINE
# ============================================================
# Import this file from FastAPI.
# The old webcam/input/OpenCV-window loop has intentionally been
# removed. The browser sends one frame to process_frame(frame).
# ============================================================

# Load once for the web server. compile=False is faster and avoids
# unnecessary optimizer state loading.
try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"CompatibleDense": CompatibleDense},
        compile=False
    )
except Exception:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

pose_timestamp_ms = 0

feature_buffer = deque(maxlen=WINDOW_SIZE)
probability_history = deque(maxlen=SMOOTHING_SIZE)

stable_class = None
stable_prediction = "COLLECTING..."
stable_confidence = 0.0
other_counter = 0

live_calories = 0.0
live_calorie_features = None
last_calorie_update = 0.0
CALORIE_UPDATE_INTERVAL = 0.35

last_calorie_exercise = None
last_calorie_rep = 0
current_exercise_calories = 0.0
last_current_exercise_calories = 0.0
session_total_calories = 0.0

session_calories = {
    "SQUAT": 0.0,
    "BICEP_CURL": 0.0,
    "SHOULDER": 0.0,
    "ABS": 0.0,
    "TRICEP": 0.0
}

_web_body_weight_kg = None

SUPPORTED_EXERCISES = {
    "ABS", "BICEP_CURL", "SHOULDER", "SQUAT", "TRICEP"
}


def set_body_weight(weight_kg):
    """Set body weight from the web application."""
    global _web_body_weight_kg, BODY_WEIGHT_KG

    value = float(weight_kg)

    if not 20.0 <= value <= 250.0:
        raise ValueError("Body weight must be between 20 and 250 kg.")

    _web_body_weight_kg = value
    BODY_WEIGHT_KG = value
    return value


def get_body_weight():
    return _web_body_weight_kg


def reset_session():
    """Reset recognition, reps and cumulative session calories."""
    global stable_class, stable_prediction, stable_confidence
    global other_counter, live_calories, live_calorie_features
    global last_calorie_update, last_calorie_exercise, last_calorie_rep
    global current_exercise_calories, last_current_exercise_calories
    global session_total_calories

    counter.reset()
    calorie_tracker.reset()

    stable_class = None
    stable_prediction = "COLLECTING..."
    stable_confidence = 0.0
    other_counter = 0

    feature_buffer.clear()
    probability_history.clear()

    live_calories = 0.0
    live_calorie_features = None
    last_calorie_update = 0.0
    last_calorie_exercise = None
    last_calorie_rep = 0
    current_exercise_calories = 0.0
    last_current_exercise_calories = 0.0
    session_total_calories = 0.0

    for name in session_calories:
        session_calories[name] = 0.0

    return get_session_summary()


def get_session_summary():
    return {
        "total_calories": round(float(session_total_calories), 2),
        "body_weight_kg": (
            round(float(_web_body_weight_kg), 1)
            if _web_body_weight_kg is not None else None
        ),
        "exercise_calories": {
            key: round(float(value), 2)
            for key, value in session_calories.items()
        },
        "reps": {
            "SQUAT": int(counter.squat_rep),
            "BICEP_CURL": int(counter.bicep_rep),
            "SHOULDER": int(counter.shoulder_rep),
            "ABS": int(counter.abs_rep),
            "TRICEP": int(counter.tricep_rep)
        }
    }


def _recognize_exercise():
    """Use the same sequence/window recognition logic as the working code."""
    global stable_class, stable_prediction
    global stable_confidence, other_counter

    if len(feature_buffer) < WINDOW_SIZE:
        return stable_prediction, stable_confidence

    window = np.array(feature_buffer, dtype=np.float32)

    indices = np.linspace(
        0, WINDOW_SIZE - 1, NUM_FRAMES
    ).astype(int)

    sequence = window[indices]

    if sequence.shape != (NUM_FRAMES, NUM_FEATURES):
        return stable_prediction, stable_confidence

    probabilities = model.predict(
        np.expand_dims(sequence, axis=0),
        verbose=0
    )[0]

    probability_history.append(probabilities.copy())

    average_probabilities = np.mean(
        np.array(probability_history),
        axis=0
    )

    best_class = int(np.argmax(average_probabilities))
    best_confidence = float(average_probabilities[best_class])
    other_probability = float(average_probabilities[7])

    if best_class == 7:
        if other_probability >= OTHER_THRESHOLD:
            other_counter += 1
        else:
            other_counter = 0

        if other_counter >= OTHER_REQUIRED_COUNT:
            stable_class = 7
            stable_prediction = "OTHER"
            stable_confidence = other_probability
    else:
        other_counter = 0

        if stable_class is None:
            stable_class = best_class
            stable_prediction = CLASS_NAMES[best_class].upper()
            stable_confidence = best_confidence

        elif stable_class == 7:
            if best_confidence >= 0.50:
                stable_class = best_class
                stable_prediction = CLASS_NAMES[best_class].upper()
                stable_confidence = best_confidence

        else:
            current_probability = float(
                average_probabilities[stable_class]
            )

            if (
                best_class != stable_class
                and best_confidence >
                current_probability + 0.12
            ):
                stable_class = best_class
                stable_prediction = CLASS_NAMES[best_class].upper()
                stable_confidence = best_confidence
            else:
                stable_confidence = current_probability

    return stable_prediction, stable_confidence


def _update_calories(exercise, reps, landmarks, frame_shape):
    """Update MET calories while preserving previous exercise totals."""
    global last_calorie_exercise, last_calorie_rep
    global current_exercise_calories, last_current_exercise_calories
    global session_total_calories, live_calories
    global live_calorie_features, last_calorie_update

    if _web_body_weight_kg is None:
        return

    h, w = frame_shape[:2]

    # New exercise = new exercise timer.
    # IMPORTANT: previous exercise calories are NOT reset.
    if last_calorie_exercise != exercise:
        calorie_tracker.start(exercise)
        last_calorie_exercise = exercise
        current_exercise_calories = 0.0
        last_current_exercise_calories = 0.0
        live_calorie_features = None
        last_calorie_update = 0.0
        last_calorie_rep = 0

    calorie_tracker.update(exercise, landmarks, w, h)

    now = time.time()
    rep_changed = reps != last_calorie_rep
    time_due = now - last_calorie_update >= CALORIE_UPDATE_INTERVAL

    if reps < 1 or not (rep_changed or time_due):
        return

    prediction, features, _, _ = calculate_live_met_calories(
        exercise,
        reps,
        _web_body_weight_kg
    )

    new_current_calories = max(0.0, float(prediction))

    # Only the increase is added to the session total.
    increment = max(
        0.0,
        new_current_calories - last_current_exercise_calories
    )

    session_total_calories += increment

    current_exercise_calories = new_current_calories
    last_current_exercise_calories = new_current_calories
    session_calories[exercise] = new_current_calories

    live_calories = session_total_calories
    live_calorie_features = features
    last_calorie_update = now
    last_calorie_rep = reps


def process_frame(frame):
    """
    Process one BGR OpenCV frame and return a JSON-safe dictionary.

    This is the only function the FastAPI route needs to call.
    """
    global pose_timestamp_ms

    if frame is None or not isinstance(frame, np.ndarray):
        return {"success": False, "error": "Invalid frame"}

    if frame.size == 0:
        return {"success": False, "error": "Empty frame"}

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    pose_timestamp_ms = max(
        pose_timestamp_ms + 1,
        int(time.monotonic() * 1000)
    )

    try:
        result = landmarker.detect_for_video(
            mp_image,
            pose_timestamp_ms
        )
    except Exception as exc:
        return {
            "success": False,
            "error": f"MediaPipe error: {exc}"
        }

    landmarks = None

    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]

        frame_features = []
        for landmark in landmarks:
            frame_features.extend([
                float(landmark.x),
                float(landmark.y),
                float(landmark.z),
                float(landmark.visibility)
            ])

        if len(frame_features) != NUM_FEATURES:
            frame_features = [0.0] * NUM_FEATURES
    else:
        frame_features = [0.0] * NUM_FEATURES

    feature_buffer.append(frame_features)

    exercise, confidence = _recognize_exercise()

    rep_count = 0
    stage = "WAIT"
    counter_info = "Waiting for exercise"

    if landmarks is not None:
        if exercise in SUPPORTED_EXERCISES:
            rep_count, stage, counter_info = update_counter(
                exercise,
                landmarks,
                frame.shape[1],
                frame.shape[0]
            )

            _update_calories(
                exercise,
                rep_count,
                landmarks,
                frame.shape
            )

        elif exercise in ("PUSH_UP", "BACK"):
            stage = "NOT READY"
            counter_info = "Counter not added yet"
        else:
            stage = "N/A"
    else:
        stage = "NO POSE"
        counter_info = "No person detected"

    if live_calorie_features is not None:
        duration_sec = float(
            live_calorie_features.get("duration_sec", 0)
        )
        reps_per_min = float(
            live_calorie_features.get("reps_per_min", 0)
        )
        rom = float(
            live_calorie_features.get(
                "primary_angle_rom_deg", 0
            )
        )
        speed = float(
            live_calorie_features.get(
                "avg_angle_speed_deg_s", 0
            )
        )
        intensity = str(
            live_calorie_features.get(
                "intensity", "analyzing"
            )
        ).upper()
        met = float(
            live_calorie_features.get(
                "met_reference", 0
            )
        )
    else:
        duration_sec = 0.0
        reps_per_min = 0.0
        rom = 0.0
        speed = 0.0
        intensity = "ANALYZING"
        met = 0.0

    return {
        "success": True,

        "exercise": exercise,
        "confidence": round(float(confidence) * 100.0, 2),

        "reps": int(rep_count),
        "stage": str(stage),
        "counter_info": str(counter_info),

        # IMPORTANT: this is cumulative across all exercises.
        "calories": round(float(session_total_calories), 2),
        "session_calories": round(
            float(session_total_calories), 2
        ),
        "current_exercise_calories": round(
            float(current_exercise_calories), 2
        ),

        "met": round(met, 2),
        "intensity": intensity,

        "duration_sec": round(duration_sec, 2),
        "reps_per_min": round(reps_per_min, 2),
        "range_of_motion": round(rom, 2),
        "movement_speed": round(speed, 2),

        "body_weight_kg": (
            round(float(_web_body_weight_kg), 1)
            if _web_body_weight_kg is not None else None
        ),

        "exercise_calories": {
            key: round(float(value), 2)
            for key, value in session_calories.items()
        },

        "all_reps": {
            "SQUAT": int(counter.squat_rep),
            "BICEP_CURL": int(counter.bicep_rep),
            "SHOULDER": int(counter.shoulder_rep),
            "ABS": int(counter.abs_rep),
            "TRICEP": int(counter.tricep_rep)
        }
    }


def close_engine():
    """Call this when FastAPI shuts down."""
    try:
        landmarker.close()
    except Exception:
        pass