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
# USER INPUT
# ============================================================

def get_user_weight():
    while True:
        try:
            value = float(input("\nEnter your body weight in kg: ").strip())

            if 20.0 <= value <= 250.0:
                return value

            print("Please enter a realistic weight between 20 and 250 kg.")

        except ValueError:
            print("Invalid input. Example: 69 or 69.5")


BODY_WEIGHT_KG = get_user_weight()

print(f"\nBody weight: {BODY_WEIGHT_KG:.1f} kg")
print("Calorie mode: MET only; 0 kcal until first completed rep.")
print("Intensity: AUTOMATIC")
print("Intensity uses live reps/min, movement speed and range of motion.")

# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam could not be opened.")
    landmarker.close()
    raise SystemExit

print("\nWebcam started.")
print("Perform ONE exercise continuously.")
print("R = reset ALL rep counters")
print("Q = quit")
print()


# ============================================================
# BICEP RECOGNITION VALIDATION
# ============================================================

def _angle_from_feature_vector(feature_vector, shoulder_idx, elbow_idx, wrist_idx):
    """Calculate an elbow angle from one 132-value pose feature vector."""
    def point(idx):
        base = idx * 4
        return (float(feature_vector[base]), float(feature_vector[base + 1]))

    return calculate_angle(
        point(shoulder_idx),
        point(elbow_idx),
        point(wrist_idx)
    )


def get_bicep_recognition_evidence(landmarks, feature_buffer):
    """Return geometry evidence used to validate BICEP_CURL recognition.

    The exercise classifier can confuse a standing pose with a bicep curl.
    A genuine curl should show elbow flexion and/or meaningful elbow-angle
    movement over time.  This function prevents a static, fully-extended
    arm posture from being displayed as BICEP_CURL.
    """
    left_current = calculate_angle(
        (landmarks[11].x, landmarks[11].y),
        (landmarks[13].x, landmarks[13].y),
        (landmarks[15].x, landmarks[15].y)
    )
    right_current = calculate_angle(
        (landmarks[12].x, landmarks[12].y),
        (landmarks[14].x, landmarks[14].y),
        (landmarks[16].x, landmarks[16].y)
    )

    current_min = min(left_current, right_current)
    current_max = max(left_current, right_current)

    recent = list(feature_buffer)[-30:]
    left_history = []
    right_history = []

    for vec in recent:
        if len(vec) != NUM_FEATURES:
            continue
        try:
            left_history.append(
                _angle_from_feature_vector(vec, 11, 13, 15)
            )
            right_history.append(
                _angle_from_feature_vector(vec, 12, 14, 16)
            )
        except Exception:
            continue

    if left_history and right_history:
        left_rom = max(left_history) - min(left_history)
        right_rom = max(right_history) - min(right_history)
        min_rom = max(left_rom, right_rom)
        min_recent_angle = min(min(left_history), min(right_history))
    else:
        min_rom = 0.0
        min_recent_angle = current_min

    # Strong evidence: an arm is clearly flexed now.
    current_flexed = current_min <= BICEP_RECOG_FLEX_ANGLE

    # Strong temporal evidence: the elbow has moved through a meaningful
    # range and has reached a flexed position.
    temporal_curl = (
        min_recent_angle <= BICEP_RECOG_STRONG_FLEX_ANGLE
        and min_rom >= BICEP_RECOG_MIN_ROM
    )

    strong_temporal_curl = (
        min_recent_angle <= BICEP_RECOG_STRONG_FLEX_ANGLE
        and min_rom >= BICEP_RECOG_STRONG_ROM
    )

    # Static standing posture: both elbows remain almost fully extended
    # and there is essentially no curl-like motion.
    static_extended = (
        current_min >= BICEP_RECOG_REST_ANGLE
        and min_recent_angle >= BICEP_RECOG_REST_ANGLE
        and min_rom < BICEP_RECOG_MIN_ROM
    )

    valid = current_flexed or temporal_curl

    return {
        "left_current": left_current,
        "right_current": right_current,
        "current_min": current_min,
        "current_max": current_max,
        "rom": min_rom,
        "min_recent_angle": min_recent_angle,
        "valid": valid,
        "strong": strong_temporal_curl or current_min <= BICEP_RECOG_STRONG_FLEX_ANGLE,
        "static_extended": static_extended,
    }


# ============================================================
# RECOGNITION STATE
# ============================================================

feature_buffer = deque(maxlen=WINDOW_SIZE)
probability_history = deque(maxlen=SMOOTHING_SIZE)

stable_class = None
stable_prediction = "COLLECTING..."
stable_confidence = 0.0

other_counter = 0
frame_count = 0


# ============================================================
# ============================================================
# LIVE CALORIE STATE
# ============================================================
# ============================================================
# SESSION CALORIE STATE
# ============================================================
# Each exercise has its own MET calorie total. Changing exercise
# starts a new exercise timer but NEVER deletes previous calories.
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

# No ML calorie model is used. Calories are MET based only.
live_ml_calories = 0.0
live_met_calories = 0.0


# MediaPipe IMAGE mode requires a monotonically increasing timestamp.
# Initialize it once before entering the webcam loop.
pose_timestamp_ms = 0

# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read webcam frame.")
        break

    frame_count += 1
    bicep_evidence = None

    # --------------------------------------------------------
    # BGR -> RGB
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    # --------------------------------------------------------
    # POSE
    # --------------------------------------------------------

    pose_timestamp_ms = max(pose_timestamp_ms + 1, int(time.monotonic() * 1000))
    try:
        result = landmarker.detect_for_video(mp_image, pose_timestamp_ms)

    except Exception as e:
        print("MediaPipe error:", e)
        continue

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    landmarks = None

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]

        frame_features = []

        for landmark in landmarks:
            frame_features.extend([
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility
            ])

        if len(frame_features) != NUM_FEATURES:
            frame_features = [0.0] * NUM_FEATURES

        draw_skeleton(frame, landmarks)

    else:
        frame_features = [0.0] * NUM_FEATURES

    feature_buffer.append(frame_features)

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    if len(feature_buffer) == WINDOW_SIZE:

        window = np.array(
            feature_buffer,
            dtype=np.float32
        )

        indices = np.linspace(
            0,
            WINDOW_SIZE - 1,
            NUM_FRAMES
        ).astype(int)

        sequence = window[indices]

        if sequence.shape == (
            NUM_FRAMES,
            NUM_FEATURES
        ):

            model_input = np.expand_dims(
                sequence,
                axis=0
            )

            predictions = model.predict(
                model_input,
                verbose=0
            )

            probabilities = predictions[0]

            probability_history.append(
                probabilities.copy()
            )

            average_probabilities = np.mean(
                np.array(probability_history),
                axis=0
            )

            best_class = int(
                np.argmax(average_probabilities)
            )

            best_confidence = float(
                average_probabilities[best_class]
            )

            other_probability = float(
                average_probabilities[7]
            )

            # ------------------------------------------------
            # OTHER
            # ------------------------------------------------

            if best_class == 7:

                if other_probability >= OTHER_THRESHOLD:
                    other_counter += 1
                else:
                    other_counter = 0

                if other_counter >= OTHER_REQUIRED_COUNT:

                    stable_class = 7
                    stable_prediction = "OTHER"
                    stable_confidence = other_probability

            # ------------------------------------------------
            # EXERCISE
            # ------------------------------------------------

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

                    # Keep the current exercise unless the new
                    # class is meaningfully stronger.
                    if (
                        best_class != stable_class
                        and
                        best_confidence >
                        current_probability + 0.12
                    ):

                        stable_class = best_class
                        stable_prediction = CLASS_NAMES[best_class].upper()
                        stable_confidence = best_confidence

                    else:
                        stable_confidence = current_probability


    # ========================================================
    # RUN ONLY THE COUNTER BELONGING TO THE STABLE EXERCISE
    # ========================================================

    rep_count = 0
    stage = "WAIT"
    counter_info = "Waiting for exercise"

    supported = {
        "ABS",
        "BICEP_CURL",
        "SHOULDER",
        "SQUAT",
        "TRICEP"
    }

    if landmarks is not None:

        if stable_prediction in supported:

            # ----------------------------------------------------
            # SESSION CALORIE TRACKING
            # ----------------------------------------------------
            # A new exercise gets its own timer. The previous exercise
            # calories stay inside session_total_calories.
            if last_calorie_exercise != stable_prediction:
                calorie_tracker.start(stable_prediction)
                last_calorie_exercise = stable_prediction

                current_exercise_calories = 0.0
                last_current_exercise_calories = 0.0
                live_calorie_features = None
                last_calorie_update = 0.0
                last_calorie_rep = 0

            rep_count, stage, counter_info = update_counter(
                stable_prediction,
                landmarks,
                frame.shape[1],
                frame.shape[0]
            )

            # Update MET features from the SAME pose landmarks.
            calorie_tracker.update(
                stable_prediction,
                landmarks,
                frame.shape[1],
                frame.shape[0]
            )

            now = time.time()
            rep_changed = rep_count != last_calorie_rep
            time_due = (
                now - last_calorie_update
                >= CALORIE_UPDATE_INTERVAL
            )

            # Calculate current exercise calories. Only the increase
            # since the previous calculation is added to the session.
            if rep_count >= 1 and (rep_changed or time_due):
                (
                    prediction,
                    features,
                    met_calories,
                    met_display
                ) = calculate_live_met_calories(
                    stable_prediction,
                    rep_count,
                    BODY_WEIGHT_KG
                )

                new_current_calories = max(0.0, float(prediction))

                calorie_increment = max(
                    0.0,
                    new_current_calories - last_current_exercise_calories
                )

                session_total_calories += calorie_increment

                current_exercise_calories = new_current_calories
                last_current_exercise_calories = new_current_calories

                session_calories[stable_prediction] = (
                    new_current_calories
                )

                # Dashboard Calories = TOTAL workout calories.
                live_calories = session_total_calories
                live_ml_calories = 0.0
                live_met_calories = new_current_calories
                live_calorie_features = features

                last_calorie_update = now
                last_calorie_rep = rep_count

        elif stable_prediction in ("PUSH_UP", "BACK"):
            stage = "NOT READY"
            counter_info = "Counter not added yet"

        else:
            stage = "N/A"

    else:
        stage = "NO POSE"


    # ========================================================
    # CLEAN BURN-EX DASHBOARD UI
    # ========================================================
    # Left  : camera + pose
    # Right : clean information dashboard
    # ========================================================

    # ---------- Dashboard settings ----------
    UI_W = 1280
    UI_H = 720
    PANEL_W = 390
    VIDEO_W = UI_W - PANEL_W

    # Resize camera to fit the left side without stretching.
    frame_h, frame_w = frame.shape[:2]
    scale = min(VIDEO_W / frame_w, UI_H / frame_h)
    new_w = max(1, int(frame_w * scale))
    new_h = max(1, int(frame_h * scale))

    video = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Dark dashboard canvas.
    dashboard = np.zeros((UI_H, UI_W, 3), dtype=np.uint8)
    dashboard[:] = (18, 20, 24)

    # Camera area background.
    dashboard[:, :VIDEO_W] = (10, 10, 10)

    # Center the camera image.
    x_offset = (VIDEO_W - new_w) // 2
    y_offset = (UI_H - new_h) // 2
    dashboard[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = video

    # ---------- Small helper functions ----------
    def ui_text(img, text, org, scale=0.55, color=(235, 235, 235),
                thickness=1):
        cv2.putText(
            img, str(text), org,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale, color, thickness, cv2.LINE_AA
        )

    def ui_card(img, x, y, w, h, title, value,
                value_color=(255, 255, 255), subtitle=None):
        # Card background
        cv2.rectangle(
            img, (x, y), (x + w, y + h),
            (29, 32, 38), -1
        )
        cv2.rectangle(
            img, (x, y), (x + w, y + h),
            (55, 59, 67), 1
        )

        ui_text(
            img, title.upper(),
            (x + 16, y + 24),
            0.38, (145, 151, 160), 1
        )

        ui_text(
            img, value,
            (x + 16, y + 62),
            0.85, value_color, 2
        )

        if subtitle:
            ui_text(
                img, subtitle,
                (x + 16, y + h - 12),
                0.34, (125, 132, 142), 1
            )

    # ---------- Camera label ----------
    cv2.rectangle(
        dashboard,
        (18, 18),
        (VIDEO_W - 18, 60),
        (12, 14, 18), -1
    )
    ui_text(
        dashboard,
        "BURN-EX  |  LIVE CAMERA",
        (34, 47),
        0.62, (245, 245, 245), 2
    )

    # Live indicator
    cv2.circle(
        dashboard,
        (VIDEO_W - 42, 39),
        6,
        (60, 210, 110),
        -1
    )
    ui_text(
        dashboard,
        "LIVE",
        (VIDEO_W - 105, 45),
        0.40, (170, 220, 185), 1
    )

    # ---------- Right panel ----------
    panel_x = VIDEO_W
    cv2.rectangle(
        dashboard,
        (panel_x, 0),
        (UI_W, UI_H),
        (22, 24, 29), -1
    )

    # Accent line
    cv2.rectangle(
        dashboard,
        (panel_x, 0),
        (UI_W, 5),
        (55, 190, 120), -1
    )

    px = panel_x + 22
    content_w = PANEL_W - 44

    # Header
    ui_text(
        dashboard, "BURN-EX",
        (px, 45), 0.90, (245, 245, 245), 2
    )
    ui_text(
        dashboard, "AI FITNESS ANALYTICS",
        (px, 68), 0.36, (130, 138, 148), 1
    )

    # ---------- Exercise status ----------
    exercise_display = stable_prediction.replace("_", " ").title()

    if stable_prediction in supported:
        exercise_color = (70, 220, 125)
        status_text = "EXERCISE DETECTED"
    elif stable_prediction == "OTHER":
        exercise_color = (80, 180, 240)
        status_text = "NO SUPPORTED EXERCISE"
    else:
        exercise_color = (180, 180, 190)
        status_text = "ANALYZING..."

    cv2.rectangle(
        dashboard,
        (px, 88),
        (px + content_w, 165),
        (31, 35, 42), -1
    )
    cv2.rectangle(
        dashboard,
        (px, 88),
        (px + 5, 165),
        exercise_color, -1
    )

    ui_text(
        dashboard, "CURRENT EXERCISE",
        (px + 20, 111), 0.34, (135, 142, 151), 1
    )
    ui_text(
        dashboard, exercise_display,
        (px + 20, 143), 0.72, exercise_color, 2
    )
    ui_text(
        dashboard, status_text,
        (px + 20, 158), 0.30, (150, 156, 165), 1
    )

    # ---------- Main metric cards ----------
    card_y = 180
    gap = 12
    card_w = (content_w - gap) // 2

    ui_card(
        dashboard,
        px, card_y, card_w, 92,
        "Repetitions",
        str(rep_count),
        (75, 220, 130),
        "VALID REPS"
    )

    ui_card(
        dashboard,
        px + card_w + gap, card_y,
        card_w, 92,
        "Calories",
        f"{session_total_calories:.1f}",
        (245, 205, 75),
        "SESSION TOTAL KCAL"
    )

    # ---------- Quality / exercise state ----------
    info_y = card_y + 104

    ui_card(
        dashboard,
        px, info_y, card_w, 78,
        "Stage",
        str(stage).replace("_", " "),
        (80, 190, 245),
        "MOVEMENT STATE"
    )

    confidence_pct = stable_confidence * 100.0
    ui_card(
        dashboard,
        px + card_w + gap, info_y,
        card_w, 78,
        "Confidence",
        f"{confidence_pct:.0f}%",
        (185, 155, 245),
        "MODEL CONFIDENCE"
    )

    # ---------- Progress / confidence bar ----------
    bar_y = info_y + 91
    ui_text(
        dashboard,
        f"RECOGNITION CONFIDENCE   {confidence_pct:.0f}%",
        (px, bar_y),
        0.34, (140, 146, 155), 1
    )

    bar_x = px
    bar_w = content_w
    bar_h = 12

    cv2.rectangle(
        dashboard,
        (bar_x, bar_y + 12),
        (bar_x + bar_w, bar_y + 12 + bar_h),
        (42, 45, 52), -1
    )

    fill_w = int(bar_w * max(0.0, min(confidence_pct / 100.0, 1.0)))
    if fill_w > 0:
        cv2.rectangle(
            dashboard,
            (bar_x, bar_y + 12),
            (bar_x + fill_w, bar_y + 12 + bar_h),
            exercise_color, -1
        )

    # ---------- Live workout details ----------
    details_y = bar_y + 48
    ui_text(
        dashboard,
        "LIVE WORKOUT DATA",
        (px, details_y),
        0.42, (220, 225, 232), 1
    )

    if live_calorie_features is not None:
        duration_value = f"{live_calorie_features['duration_sec']:.1f} s"
        rpm_value = f"{live_calorie_features['reps_per_min']:.1f}"
        rom_value = f"{live_calorie_features['primary_angle_rom_deg']:.1f} deg"
        speed_value = f"{live_calorie_features['avg_angle_speed_deg_s']:.1f} deg/s"
    else:
        duration_value = "--"
        rpm_value = "--"
        rom_value = "--"
        speed_value = "--"

    details = [
        ("Duration", duration_value),
        ("Reps / min", rpm_value),
        ("Range of motion", rom_value),
        ("Movement speed", speed_value),
        ("Body weight", f"{BODY_WEIGHT_KG:.1f} kg"),
        ("Intensity", (
            live_calorie_features["intensity"].upper()
            if live_calorie_features is not None
            else "ANALYZING"
        )),
    ]

    row_y = details_y + 29
    row_h = 30

    for i, (label, value) in enumerate(details):
        yy = row_y + i * row_h

        # Separator
        cv2.line(
            dashboard,
            (px, yy + 8),
            (px + content_w, yy + 8),
            (43, 46, 53), 1
        )

        ui_text(
            dashboard, label,
            (px + 4, yy + 27),
            0.39, (135, 142, 151), 1
        )

        # Right aligned value
        (tw, th), _ = cv2.getTextSize(
            value,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            1
        )
        ui_text(
            dashboard,
            value,
            (px + content_w - tw, yy + 27),
            0.43,
            (225, 228, 233),
            1
        )

    # ---------- Bottom status ----------
    bottom_y = UI_H - 67

    cv2.rectangle(
        dashboard,
        (px, bottom_y),
        (px + content_w, UI_H - 18),
        (29, 32, 38), -1
    )

    ui_text(
        dashboard,
        counter_info,
        (px + 14, bottom_y + 24),
        0.36, (165, 172, 181), 1
    )

    ui_text(
        dashboard,
        f"Session total: {session_total_calories:.1f} kcal",
        (px + 14, bottom_y + 45),
        0.35, (170, 185, 175), 1
    )

    ui_text(
        dashboard,
        "Q  Quit",
        (px + content_w - 82, bottom_y + 45),
        0.35, (125, 132, 142), 1
    )

    # ---------- Validation notice ----------
    cv2.rectangle(
        dashboard,
        (18, UI_H - 45),
        (VIDEO_W - 18, UI_H - 18),
        (25, 27, 32), -1
    )
    ui_text(
        dashboard,
        "Calories are cumulative across ALL exercises in this workout.",
        (32, UI_H - 27),
        0.38, (145, 151, 160), 1
    )

    # ---------- Show clean dashboard ----------
    cv2.namedWindow(
        "Burn-Ex | AI Fitness Dashboard",
        cv2.WINDOW_NORMAL
    )
    cv2.resizeWindow(
        "Burn-Ex | AI Fitness Dashboard",
        UI_W,
        UI_H
    )
    cv2.imshow(
        "Burn-Ex | AI Fitness Dashboard",
        dashboard
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("r"):
        counter.reset()
        calorie_tracker.reset()
        stable_class = None
        stable_prediction = "COLLECTING..."
        stable_confidence = 0.0
        probability_history.clear()
        feature_buffer.clear()
        other_counter = 0
        live_calories = 0.0
        live_ml_calories = 0.0
        live_met_calories = 0.0
        live_calorie_features = None
        last_calorie_update = 0.0
        last_calorie_exercise = None
        last_calorie_rep = 0

        current_exercise_calories = 0.0
        last_current_exercise_calories = 0.0
        session_total_calories = 0.0

        for exercise_name in session_calories:
            session_calories[exercise_name] = 0.0

        print("\nAll rep counters and SESSION CALORIES reset.")


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print("\nProgram stopped.")
print("Body weight used :", f"{BODY_WEIGHT_KG:.1f} kg")
print("=" * 60)
print("FINAL COUNTS")
print("=" * 60)
print("Squat   :", counter.squat_rep)
print("Bicep   :", counter.bicep_rep)
print("Shoulder:", counter.shoulder_rep)
print("Abs     :", counter.abs_rep)
print("Tricep  :", counter.tricep_rep)
print("=" * 60)
print("CALORIE BREAKDOWN")
print("=" * 60)
print("Squat    :", f"{session_calories['SQUAT']:.2f} kcal")
print("Bicep    :", f"{session_calories['BICEP_CURL']:.2f} kcal")
print("Shoulder :", f"{session_calories['SHOULDER']:.2f} kcal")
print("Abs      :", f"{session_calories['ABS']:.2f} kcal")
print("Tricep   :", f"{session_calories['TRICEP']:.2f} kcal")
print("-" * 60)
print("SESSION TOTAL:", f"{session_total_calories:.2f} kcal")