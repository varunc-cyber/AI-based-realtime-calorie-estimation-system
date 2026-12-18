import cv2
import numpy as np
import tensorflow as tf

class CompatibleDense(tf.keras.layers.Dense):
    def __init__(self, *args, quantization_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        
import mediapipe as mp
import math
import time
import os
import joblib
import pandas as pd

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# BURN-EX
# MODEL 2 EXERCISE RECOGNITION + 5 WORKING REP COUNTERS
# ============================================================

MODEL_PATH = "models/burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"
CALORIE_MODEL_PATH = "models/burnex_calorie_model.pkl"

# LIVE TEST SETTINGS
# User enters body weight when the program starts.
# Exercise intensity is calculated automatically from live movement.
BODY_WEIGHT_KG = None
TEST_INTENSITY = "moderate"  # fallback only

# These MET values match the synthetic training dataset used for
# the first calorie-model experiment.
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
print("BURN-EX - REAL-TIME EXERCISE + REP COUNTER")
print("=" * 70)

print("\nLoading TensorFlow model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded.")
print("Input :", model.input_shape)
print("Output:", model.output_shape)

print("\nLoading calorie model...")
if not os.path.exists(CALORIE_MODEL_PATH):
    print("ERROR: Calorie model not found:", CALORIE_MODEL_PATH)
    raise SystemExit(1)
calorie_model = joblib.load(CALORIE_MODEL_PATH)
print("Calorie model loaded.")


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
        self.bicep_stage = "down"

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
BICEP_DOWN_ANGLE = 150
BICEP_UP_ANGLE = 60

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
    # Exact working bicep logic:
    # right shoulder(12) -> right elbow(14) -> right wrist(16)

    shoulder = landmarks[12]
    elbow = landmarks[14]
    wrist = landmarks[16]

    shoulder_point = (
        int(shoulder.x * w),
        int(shoulder.y * h)
    )

    elbow_point = (
        int(elbow.x * w),
        int(elbow.y * h)
    )

    wrist_point = (
        int(wrist.x * w),
        int(wrist.y * h)
    )

    angle = calculate_angle(
        shoulder_point,
        elbow_point,
        wrist_point
    )

    if angle > BICEP_DOWN_ANGLE:
        counter.bicep_stage = "down"

    if (
        angle < BICEP_UP_ANGLE
        and counter.bicep_stage == "down"
    ):
        counter.bicep_stage = "up"
        counter.bicep_rep += 1

    return (
        counter.bicep_rep,
        counter.bicep_stage.upper(),
        f"Elbow: {angle:.1f}"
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

def calculate_auto_intensity(exercise, reps_per_min, avg_speed_deg_s,
                             peak_speed_deg_s, rom_deg):
    """
    Estimate low / moderate / high intensity from live movement.

    Inputs:
      - repetitions per minute
      - average joint-angle speed
      - range of motion

    This is a project-level heuristic, not a medical measurement.
    """

    thresholds = {
        "SQUAT":      (8.0, 16.0),
        "BICEP_CURL": (10.0, 22.0),
        "SHOULDER":   (8.0, 18.0),
        "ABS":        (8.0, 18.0),
        "TRICEP":     (8.0, 18.0),
    }

    low_rpm, high_rpm = thresholds.get(exercise, (8.0, 18.0))
    score = 0.0

    # Repetition-rate contribution
    if reps_per_min >= high_rpm:
        score += 2.0
    elif reps_per_min >= low_rpm:
        score += 1.0

    # Movement-speed contribution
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
    elif score >= 1.0:
        return "moderate"
    return "low"


def get_auto_intensity(features):
    if features is None:
        return "moderate"

    return calculate_auto_intensity(
        features["exercise"],
        features["reps_per_min"],
        features["avg_angle_speed_deg_s"],
        features["peak_angle_speed_deg_s"],
        features["primary_angle_rom_deg"],
    )


# LIVE CALORIE FEATURE TRACKER
# ============================================================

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
                (int(landmarks[23].x*w), int(landmarks[23].y*h)),
                (int(landmarks[25].x*w), int(landmarks[25].y*h)),
                (int(landmarks[27].x*w), int(landmarks[27].y*h))
            )

        if exercise == "BICEP_CURL":
            return calculate_angle(
                (int(landmarks[12].x*w), int(landmarks[12].y*h)),
                (int(landmarks[14].x*w), int(landmarks[14].y*h)),
                (int(landmarks[16].x*w), int(landmarks[16].y*h))
            )

        if exercise == "SHOULDER":
            left = calculate_angle(
                (int(landmarks[11].x*w), int(landmarks[11].y*h)),
                (int(landmarks[13].x*w), int(landmarks[13].y*h)),
                (int(landmarks[15].x*w), int(landmarks[15].y*h))
            )
            right = calculate_angle(
                (int(landmarks[12].x*w), int(landmarks[12].y*h)),
                (int(landmarks[14].x*w), int(landmarks[14].y*h)),
                (int(landmarks[16].x*w), int(landmarks[16].y*h))
            )
            return (left + right) / 2.0

        if exercise == "ABS":
            return abs(calculate_torso_angle(
                landmarks[11], landmarks[12],
                landmarks[23], landmarks[24]
            ))

        if exercise == "TRICEP":
            left = calculate_angle(
                (int(landmarks[11].x*w), int(landmarks[11].y*h)),
                (int(landmarks[13].x*w), int(landmarks[13].y*h)),
                (int(landmarks[15].x*w), int(landmarks[15].y*h))
            )
            right = calculate_angle(
                (int(landmarks[12].x*w), int(landmarks[12].y*h)),
                (int(landmarks[14].x*w), int(landmarks[14].y*h)),
                (int(landmarks[16].x*w), int(landmarks[16].y*h))
            )
            return (left + right) / 2.0

        return None

    def update(self, exercise, landmarks, w, h):
        if self.active_exercise != exercise:
            self.start(exercise)

        angle = self.primary_angle(exercise, landmarks, w, h)
        if angle is None:
            return

        now = time.time()

        self.angle_sum += angle
        self.angle_count += 1
        self.angle_min = angle if self.angle_min is None else min(self.angle_min, angle)
        self.angle_max = angle if self.angle_max is None else max(self.angle_max, angle)

        if self.last_angle is not None and self.last_angle_time is not None:
            dt = now - self.last_angle_time
            if dt > 0:
                speed = min(abs(angle - self.last_angle) / dt, 1000.0)
                self.speed_sum += speed
                self.speed_count += 1
                self.peak_speed = max(self.peak_speed, speed)

        self.last_angle = angle
        self.last_angle_time = now

    def features(self, exercise, reps):
        if self.start_time is None or self.angle_count == 0:
            return None

        duration = max(time.time() - self.start_time, 0.1)
        avg_angle = self.angle_sum / self.angle_count
        angle_min = self.angle_min if self.angle_min is not None else avg_angle
        angle_max = self.angle_max if self.angle_max is not None else avg_angle
        rom = max(angle_max - angle_min, 0.0)
        avg_speed = self.speed_sum / self.speed_count if self.speed_count else 0.0
        reps_per_min = reps / (duration / 60.0)

        avg_speed = (
            self.speed_sum / self.speed_count
            if self.speed_count else 0.0
        )

        intensity = calculate_auto_intensity(
            exercise,
            reps_per_min,
            avg_speed,
            self.peak_speed,
            rom,
        )

        met = MET_VALUES[exercise][intensity]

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
            "movement_intensity_deg_s": avg_speed,
        }


calorie_tracker = CalorieFeatureTracker()

def met_calorie_baseline(exercise, intensity, weight_kg, duration_sec):
    """
    Independent MET baseline:
    kcal = MET * 3.5 * body_weight_kg / 200 * duration_minutes

    MET is a baseline/sanity check, not ground truth.
    """
    if exercise not in MET_VALUES:
        return 0.0

    met = float(
        MET_VALUES[exercise].get(
            intensity,
            3.5
        )
    )

    minutes = max(
        0.0,
        float(duration_sec)
    ) / 60.0

    return max(
        0.0,
        met * 3.5 * float(weight_kg) / 200.0 * minutes
    )


def final_calorie_estimate(ml_prediction, met_prediction, reps):
    """
    ML is the primary estimator.
    MET stabilizes short/out-of-distribution live predictions.

    This is NOT an exact physiological measurement.
    """
    if reps < 1:
        return 0.0

    ml = max(0.0, float(ml_prediction))
    met = max(0.0, float(met_prediction))

    if met <= 0.0:
        return ml

    # Your current training targets are MET-derived, so do not allow
    # the ML regression to produce a wildly different short-session value.
    bounded_ml = min(
        max(ml, 0.50 * met),
        1.50 * met
    )

    # ML remains the main estimate; MET is the stabilizing baseline.
    return max(
        0.0,
        0.70 * bounded_ml + 0.30 * met
    )


def predict_live_calories(exercise, reps):
    features = calorie_tracker.features(
        exercise,
        reps
    )

    if features is None:
        return None, None, 0.0, 0.0

    # Before the first completed repetition, display exactly 0.
    if reps < 1:
        return 0.0, features, 0.0, 0.0

    try:
        x = pd.DataFrame(
            [features]
        )

        # Keep exactly the feature order used during model training.
        if hasattr(
            calorie_model,
            "feature_names_in_"
        ):
            x = x[
                list(
                    calorie_model.feature_names_in_
                )
            ]

        ml_prediction = float(
            calorie_model.predict(x)[0]
        )

    except Exception as e:
        print(
            "Calorie prediction error:",
            e
        )
        ml_prediction = 0.0

    met_prediction = met_calorie_baseline(
        exercise,
        features.get(
            "intensity",
            "moderate"
        ),
        features.get(
            "body_weight_kg",
            BODY_WEIGHT_KG
        ),
        features.get(
            "duration_sec",
            0.0
        )
    )

    final_prediction = final_calorie_estimate(
        ml_prediction,
        met_prediction,
        reps
    )

    return (
        final_prediction,
        features,
        ml_prediction,
        met_prediction
    )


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
print("Calorie mode: ML + MET baseline; 0 kcal until first completed rep.")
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
# RECOGNITION STATE
# ============================================================

feature_buffer = deque(maxlen=WINDOW_SIZE)
probability_history = deque(maxlen=SMOOTHING_SIZE)

stable_class = None
stable_prediction = "COLLECTING..."
stable_confidence = 0.0

other_counter = 0
frame_count = 0
pose_timestamp_ms = 0
AI_EVERY_N_FRAMES = 4
last_ai_frame = -AI_EVERY_N_FRAMES

# ============================================================
# LIVE CALORIE STATE
# ============================================================
live_calories = 0.0
live_calorie_features = None
last_calorie_update = 0.0
CALORIE_UPDATE_INTERVAL = 0.35
last_calorie_exercise = None
last_calorie_rep = 0
live_ml_calories = 0.0
live_met_calories = 0.0

# The calorie model predicts cumulative/session calories.
# Keep the display at 0 until the first completed repetition.


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read webcam frame.")
        break

    frame_count += 1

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
        # Do not insert a fake all-zero pose when the person disappears.
        # Keep the last real pose only for short tracking gaps.
        frame_features = feature_buffer[-1].copy() if feature_buffer else None

    if frame_features is not None:
        feature_buffer.append(frame_features)

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    if (
        len(feature_buffer) == WINDOW_SIZE
        and frame_count - last_ai_frame >= AI_EVERY_N_FRAMES
    ):

        last_ai_frame = frame_count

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

            try:
                predictions = model(model_input, training=False).numpy()
            except Exception:
                predictions = model.predict(model_input, verbose=0)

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

            # Start/reset calorie feature tracking when the stable
            # exercise changes. Existing rep counters are untouched.
            if last_calorie_exercise != stable_prediction:
                calorie_tracker.start(stable_prediction)
                last_calorie_exercise = stable_prediction
                live_calories = 0.0
                live_ml_calories = 0.0
                live_met_calories = 0.0
                live_calorie_features = None
                last_calorie_rep = 0

            rep_count, stage, counter_info = update_counter(
                stable_prediction,
                landmarks,
                frame.shape[1],
                frame.shape[0]
            )

            # Update live calorie features from the SAME pose landmarks.
            calorie_tracker.update(
                stable_prediction,
                landmarks,
                frame.shape[1],
                frame.shape[0]
            )

            now = time.time()
            rep_changed = rep_count != last_calorie_rep
            time_due = now - last_calorie_update >= CALORIE_UPDATE_INTERVAL

            # Recalculate immediately after a completed rep, and periodically
            # while the same exercise continues.
            if rep_count >= 1 and (rep_changed or time_due):
                (
                    prediction,
                    features,
                    ml_prediction,
                    met_prediction
                ) = predict_live_calories(
                    stable_prediction,
                    rep_count
                )

                if prediction is not None:
                    # Calories are cumulative for the active exercise.
                    # Never allow the display to move backwards.
                    live_calories = max(
                        live_calories,
                        prediction,
                        0.0
                    )
                    live_ml_calories = max(
                        live_ml_calories,
                        ml_prediction,
                        0.0
                    )
                    live_met_calories = max(
                        live_met_calories,
                        met_prediction,
                        0.0
                    )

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
        "--" if live_calories is None else f"{live_calories:.1f}",
        (245, 205, 75),
        "KCAL ESTIMATE"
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
        "R  Reset workout",
        (px + 14, bottom_y + 45),
        0.35, (125, 132, 142), 1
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
        "Calories are cumulative for the current exercise session.",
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
        live_ml_calories = 0.0
        live_met_calories = 0.0
        live_calorie_features = None
        last_calorie_update = 0.0
        last_calorie_exercise = None
        last_calorie_rep = 0
        print("\nAll rep counters and calorie features reset.")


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