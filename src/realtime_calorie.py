import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import math
import time

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============================================================
# BURN-EX
# MODEL 2 EXERCISE RECOGNITION + 5 WORKING REP COUNTERS
# + MET CALORIE ESTIMATION
# ============================================================

MODEL_PATH = "models/burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"

NUM_FRAMES = 30
NUM_FEATURES = 132
WINDOW_SIZE = 90

SMOOTHING_SIZE = 7
OTHER_THRESHOLD = 0.65
OTHER_REQUIRED_COUNT = 4

# ============================================================
# MET CALCULATOR
# ============================================================

try:
    from calorie.met_calculator import estimate_calories
except ImportError:
    print("ERROR: Could not import calorie.met_calculator")
    print("Make sure this file exists:")
    print("calorie/met_calculator.py")
    raise SystemExit


# ============================================================
# EXERCISE CLASSES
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


# ============================================================
# SUPPORTED COUNTERS
# ============================================================

SUPPORTED_COUNTERS = {
    "ABS",
    "BICEP_CURL",
    "SHOULDER",
    "SQUAT",
    "TRICEP"
}


# ============================================================
# POSE CONNECTIONS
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
    (28, 30), (28, 32),

    (29, 31), (30, 32)
]


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("BURN-EX - REAL-TIME EXERCISE + REP COUNTER + CALORIES")
print("=" * 70)

print("\nLoading TensorFlow model...")

model = tf.keras.models.load_model(MODEL_PATH)

@tf.function(reduce_retracing=True)
def fast_model_predict(x):
    return model(x, training=False)

print("Model loaded.")
print("Input :", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# USER BODY WEIGHT
# ============================================================

while True:

    try:

        body_weight = float(
            input("\nEnter your body weight (kg): ")
        )

        if body_weight <= 0 or body_weight > 300:
            print("Please enter a valid weight between 1 and 300 kg.")
            continue

        break

    except ValueError:

        print("Please enter a valid number.")


# ============================================================
# AUTOMATIC INTENSITY
# ============================================================

# Intensity is inferred from the completed-rep rate.
# Thresholds can be tuned later using real recordings.
INTENSITY_THRESHOLDS = {
    "SQUAT":      (6.0, 12.0),
    "BICEP_CURL": (6.0, 12.0),
    "SHOULDER":   (6.0, 12.0),
    "ABS":        (6.0, 12.0),
    "TRICEP":     (6.0, 12.0),
    "PUSH_UP":    (6.0, 12.0),
    "BACK":       (6.0, 12.0),
}

intensity = "moderate"

# ============================================================
# MEDIAPIPE
# ============================================================

print("\nLoading MediaPipe...")

base_options = python.BaseOptions(
    model_asset_path=POSE_MODEL
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = vision.PoseLandmarker.create_from_options(
    options
)

print("MediaPipe ready.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_angle(a, b, c):

    angle = math.degrees(
        math.atan2(
            c[1] - b[1],
            c[0] - b[0]
        )
        -
        math.atan2(
            a[1] - b[1],
            a[0] - b[0]
        )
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
        math.atan2(
            sx - hx,
            -(sy - hy)
        )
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
        (
            int(hip.x * w),
            int(hip.y * h)
        ),
        (
            int(knee.x * w),
            int(knee.y * h)
        ),
        (
            int(ankle.x * w),
            int(ankle.y * h)
        )
    )

    if counter.squat_smoothed_angle is None:

        counter.squat_smoothed_angle = angle

    else:

        counter.squat_smoothed_angle = (
            SQUAT_ALPHA * angle
            +
            (1 - SQUAT_ALPHA)
            * counter.squat_smoothed_angle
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

            if (
                now - counter.squat_last_rep_time
                >= SQUAT_REP_COOLDOWN
            ):

                counter.squat_rep += 1
                counter.squat_last_rep_time = now

            counter.squat_stage = "UP"
            counter.squat_up_counter = 0

    return (
        counter.squat_rep,
        counter.squat_stage,
        f"Knee: {angle:.1f}"
    )


def update_bicep(landmarks, w, h):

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
        and
        counter.bicep_stage == "down"
    ):

        counter.bicep_stage = "up"
        counter.bicep_rep += 1

    return (
        counter.bicep_rep,
        counter.bicep_stage.upper(),
        f"Elbow: {angle:.1f}"
    )


def update_shoulder(landmarks, w, h):

    left_raw = calculate_angle(
        (
            int(landmarks[11].x * w),
            int(landmarks[11].y * h)
        ),
        (
            int(landmarks[13].x * w),
            int(landmarks[13].y * h)
        ),
        (
            int(landmarks[15].x * w),
            int(landmarks[15].y * h)
        )
    )

    right_raw = calculate_angle(
        (
            int(landmarks[12].x * w),
            int(landmarks[12].y * h)
        ),
        (
            int(landmarks[14].x * w),
            int(landmarks[14].y * h)
        ),
        (
            int(landmarks[16].x * w),
            int(landmarks[16].y * h)
        )
    )

    raw_average = (
        left_raw + right_raw
    ) / 2.0

    if counter.shoulder_left_smooth is None:

        counter.shoulder_left_smooth = left_raw

    else:

        counter.shoulder_left_smooth = (
            SHOULDER_ALPHA * left_raw
            +
            (1 - SHOULDER_ALPHA)
            * counter.shoulder_left_smooth
        )

    if counter.shoulder_right_smooth is None:

        counter.shoulder_right_smooth = right_raw

    else:

        counter.shoulder_right_smooth = (
            SHOULDER_ALPHA * right_raw
            +
            (1 - SHOULDER_ALPHA)
            * counter.shoulder_right_smooth
        )

    left_display = counter.shoulder_left_smooth
    right_display = counter.shoulder_right_smooth

    now = time.time()

    if counter.shoulder_stage == "DOWN":

        if raw_average >= SHOULDER_UP_ANGLE:

            counter.shoulder_stage = "UP"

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
        sum(counter.abs_angle_history)
        /
        len(counter.abs_angle_history)
    )

    if counter.abs_stage == "CENTER":

        if abs(smooth_angle) >= ABS_BEND_ANGLE:

            counter.abs_bend_counter += 1

        else:

            counter.abs_bend_counter = 0

        if counter.abs_bend_counter >= ABS_CONFIRM_FRAMES:

            counter.abs_stage = "BENDING"
            counter.abs_center_counter = 0
            counter.abs_bend_counter = 0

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

    left_angle = calculate_angle(
        (
            int(landmarks[11].x * w),
            int(landmarks[11].y * h)
        ),
        (
            int(landmarks[13].x * w),
            int(landmarks[13].y * h)
        ),
        (
            int(landmarks[15].x * w),
            int(landmarks[15].y * h)
        )
    )

    right_angle = calculate_angle(
        (
            int(landmarks[12].x * w),
            int(landmarks[12].y * h)
        ),
        (
            int(landmarks[14].x * w),
            int(landmarks[14].y * h)
        ),
        (
            int(landmarks[16].x * w),
            int(landmarks[16].y * h)
        )
    )

    raw_average = (
        left_angle + right_angle
    ) / 2.0

    difference = abs(
        left_angle - right_angle
    )

    counter.tricep_angle_history.append(
        raw_average
    )

    average_angle = (
        sum(counter.tricep_angle_history)
        /
        len(counter.tricep_angle_history)
    )

    synchronized = (
        difference <= TRICEP_MAX_ARM_DIFFERENCE
    )

    is_flexed = (
        average_angle <= TRICEP_FLEX_THRESHOLD
        and synchronized
    )

    is_extended = (
        average_angle >= TRICEP_EXTEND_THRESHOLD
        and synchronized
    )

    if not counter.tricep_initialized:

        if is_extended:

            counter.tricep_stage = "EXTENDED"
            counter.tricep_initialized = True

        elif is_flexed:

            counter.tricep_stage = "FLEXED"
            counter.tricep_initialized = True

    if (
        counter.tricep_initialized
        and
        counter.tricep_stage == "EXTENDED"
    ):

        counter.tricep_extend_counter = 0

        if is_flexed:

            counter.tricep_flex_counter += 1

        else:

            counter.tricep_flex_counter = 0

        if (
            counter.tricep_flex_counter
            >= TRICEP_CONFIRM_FRAMES
        ):

            counter.tricep_stage = "FLEXED"
            counter.tricep_flex_counter = 0

    elif (
        counter.tricep_initialized
        and
        counter.tricep_stage == "FLEXED"
    ):

        counter.tricep_flex_counter = 0

        if is_extended:

            counter.tricep_extend_counter += 1

        else:

            counter.tricep_extend_counter = 0

        if (
            counter.tricep_extend_counter
            >= TRICEP_CONFIRM_FRAMES
        ):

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

        return update_squat(
            landmarks,
            w,
            h
        )

    if exercise == "BICEP_CURL":

        return update_bicep(
            landmarks,
            w,
            h
        )

    if exercise == "SHOULDER":

        return update_shoulder(
            landmarks,
            w,
            h
        )

    if exercise == "ABS":

        return update_abs(landmarks)

    if exercise == "TRICEP":

        return update_tricep(
            landmarks,
            w,
            h
        )

    return (
        0,
        "N/A",
        "Counter not available"
    )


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
# REAL-TIME + FINAL CALORIE STATE
# ============================================================

total_calories = 0.0

active_exercise = None
active_segment_start = None
last_recognized_time = None

# Keep a short grace period for recognition flicker.
EXERCISE_GRACE_SECONDS = 1.5

# Rep count at the beginning of the current exercise segment.
segment_start_rep = 0

# Completed exercise records for final summary.
exercise_sessions = []


def get_rep_rate(exercise, duration_seconds):
    if exercise not in SUPPORTED_COUNTERS or duration_seconds <= 0:
        return 0.0

    reps_now = get_current_rep(exercise)
    segment_reps = max(
        0,
        reps_now - segment_start_rep
    )

    return segment_reps / (duration_seconds / 60.0)


def intensity_from_rate(exercise, rep_rate):
    low_limit, high_limit = INTENSITY_THRESHOLDS.get(
        exercise,
        (6.0, 12.0)
    )

    if rep_rate < low_limit:
        return "low"

    if rep_rate < high_limit:
        return "moderate"

    return "high"


def calculate_segment_calories(
    exercise,
    duration_seconds,
    rep_rate
):
    if exercise not in SUPPORTED_COUNTERS:
        return 0.0, 0.0, "moderate"

    final_intensity = intensity_from_rate(
        exercise,
        rep_rate
    )

    if duration_seconds <= 0:
        return 0.0, 0.0, final_intensity

    try:
        result = estimate_calories(
            exercise=exercise.lower(),
            body_weight_kg=body_weight,
            duration_minutes=duration_seconds / 60.0,
            intensity=final_intensity
        )

        return (
            float(result["calories"]),
            float(result["met"]),
            final_intensity
        )

    except Exception as e:
        print(
            f"\nCalorie calculation warning for "
            f"{exercise}: {e}"
        )

        # Fallback MET values if the calculator cannot resolve
        # the exercise/intensity combination.
        fallback_met = {
            "SQUAT": 5.0,
            "BICEP_CURL": 3.5,
            "SHOULDER": 3.5,
            "ABS": 3.0,
            "TRICEP": 3.5,
            "PUSH_UP": 3.0,
            "BACK": 3.5,
        }.get(exercise, 3.0)

        calories = (
            fallback_met
            * 3.5
            * body_weight
            / 200.0
            * (duration_seconds / 60.0)
        )

        return (
            calories,
            fallback_met,
            final_intensity
        )


def finalize_active_exercise(end_time):
    """
    Finalize the current exercise exactly once.

    Final calories are calculated from:
        completed duration
        completed reps
        final rep rate
        final intensity
        MET
        body weight
    """

    global total_calories
    global active_exercise
    global active_segment_start
    global segment_start_rep

    if (
        active_exercise is None
        or active_segment_start is None
    ):
        return

    duration = max(
        0.0,
        end_time - active_segment_start
    )

    reps_now = get_current_rep(active_exercise)

    segment_reps = max(
        0,
        reps_now - segment_start_rep
    )

    rep_rate = 0.0

    if duration > 0:
        rep_rate = (
            segment_reps
            /
            (duration / 60.0)
        )

    calories, met, final_intensity = (
        calculate_segment_calories(
            active_exercise,
            duration,
            rep_rate
        )
    )

    record = {
        "exercise": active_exercise,
        "reps": segment_reps,
        "seconds": duration,
        "rep_rate": rep_rate,
        "intensity": final_intensity,
        "met": met,
        "calories": calories,
        "weight": body_weight,
    }

    exercise_sessions.append(record)
    total_calories += calories

    # Reset per-exercise state.
    active_exercise = None
    active_segment_start = None
    segment_start_rep = 0


def update_real_time_calories(
    detected_exercise,
    current_time
):
    """
    Manage the per-exercise timer and live calories.

    When exercise changes:
        old exercise -> finalized
        new exercise -> timer starts at 00:00
    """

    global active_exercise
    global active_segment_start
    global segment_start_rep
    global last_recognized_time

    supported = detected_exercise in SUPPORTED_COUNTERS

    if supported:

        last_recognized_time = current_time

        # Start first exercise.
        if active_exercise is None:

            active_exercise = detected_exercise
            active_segment_start = current_time
            segment_start_rep = get_current_rep(
                detected_exercise
            )

        # Exercise changed.
        elif detected_exercise != active_exercise:

            finalize_active_exercise(
                current_time
            )

            active_exercise = detected_exercise
            active_segment_start = current_time
            segment_start_rep = get_current_rep(
                detected_exercise
            )

    elif (
        active_exercise is not None
        and
        last_recognized_time is not None
        and
        current_time - last_recognized_time
        <= EXERCISE_GRACE_SECONDS
    ):

        # Temporary recognition flicker.
        pass

    else:

        # Exercise genuinely stopped / changed to OTHER.
        finalize_active_exercise(
            current_time
        )

        last_recognized_time = None

        return {
            "duration": 0.0,
            "reps": 0,
            "rate": 0.0,
            "intensity": "waiting",
            "met": 0.0,
            "exercise_calories": 0.0,
            "total_calories": total_calories,
        }

    # Live values for current exercise.
    duration = max(
        0.0,
        current_time - active_segment_start
    )

    reps_now = get_current_rep(
        active_exercise
    )

    segment_reps = max(
        0,
        reps_now - segment_start_rep
    )

    rep_rate = get_rep_rate(
        active_exercise,
        duration
    )

    live_intensity = intensity_from_rate(
        active_exercise,
        rep_rate
    )

    live_calories, live_met, _ = (
        calculate_segment_calories(
            active_exercise,
            duration,
            rep_rate
        )
    )

    return {
        "duration": duration,
        "reps": segment_reps,
        "rate": rep_rate,
        "intensity": live_intensity,
        "met": live_met,
        "exercise_calories": live_calories,
        "total_calories": (
            total_calories + live_calories
        ),
    }


def reset_calories():
    global total_calories
    global active_exercise
    global active_segment_start
    global last_recognized_time
    global segment_start_rep

    total_calories = 0.0
    active_exercise = None
    active_segment_start = None
    last_recognized_time = None
    segment_start_rep = 0

    exercise_sessions.clear()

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
print("R = reset ALL reps + calories")
print("Q = quit")
print()


# ============================================================
# RECOGNITION STATE
# ============================================================

feature_buffer = deque(
    maxlen=WINDOW_SIZE
)

probability_history = deque(
    maxlen=SMOOTHING_SIZE
)

stable_class = None
stable_prediction = "COLLECTING..."
stable_confidence = 0.0

other_counter = 0
frame_count = 0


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

    try:

        result = landmarker.detect(
            mp_image
        )

    except KeyboardInterrupt:

        print("\nPose processing interrupted. Stopping safely...")
        break

    except Exception as e:

        print(
            "MediaPipe error:",
            e
        )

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

            frame_features = [
                0.0
            ] * NUM_FEATURES

        draw_skeleton(
            frame,
            landmarks
        )

    else:

        frame_features = [
            0.0
        ] * NUM_FEATURES

    feature_buffer.append(
        frame_features
    )


    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    # Run the classifier less often than MediaPipe.
    # The counter/timer continue every camera frame.
    MODEL_EVERY_N_FRAMES = 10

    if (
        len(feature_buffer) == WINDOW_SIZE
        and
        frame_count % MODEL_EVERY_N_FRAMES == 0
    ):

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
            ).astype(np.float32)

            try:
                # Direct TensorFlow execution is much lighter than
                # Keras model.predict(), which creates an internal
                # tf.data iterator.
                predictions = fast_model_predict(
                    tf.convert_to_tensor(
                        model_input,
                        dtype=tf.float32
                    )
                ).numpy()

                probabilities = predictions[0]

                probability_history.append(
                    probabilities.copy()
                )

                average_probabilities = np.mean(
                    np.array(
                        probability_history
                    ),
                    axis=0
                )

                best_class = int(
                    np.argmax(
                        average_probabilities
                    )
                )

                best_confidence = float(
                    average_probabilities[
                        best_class
                    ]
                )

                other_probability = float(
                    average_probabilities[7]
                )

                # ------------------------------------------------
                # OTHER
                # ------------------------------------------------

                if best_class == 7:

                    if (
                        other_probability
                        >= OTHER_THRESHOLD
                    ):
                        other_counter += 1
                    else:
                        other_counter = 0

                    if (
                        other_counter
                        >= OTHER_REQUIRED_COUNT
                    ):

                        stable_class = 7
                        stable_prediction = "OTHER"
                        stable_confidence = (
                            other_probability
                        )

                # ------------------------------------------------
                # EXERCISE
                # ------------------------------------------------

                else:

                    other_counter = 0

                    if stable_class is None:

                        stable_class = best_class

                        stable_prediction = (
                            CLASS_NAMES[
                                best_class
                            ].upper()
                        )

                        stable_confidence = (
                            best_confidence
                        )

                    elif stable_class == 7:

                        if best_confidence >= 0.50:

                            stable_class = best_class

                            stable_prediction = (
                                CLASS_NAMES[
                                    best_class
                                ].upper()
                            )

                            stable_confidence = (
                                best_confidence
                            )

                    else:

                        current_probability = float(
                            average_probabilities[
                                stable_class
                            ]
                        )

                        # Require the new exercise to be
                        # meaningfully stronger.
                        if (
                            best_class != stable_class
                            and
                            best_confidence
                            >
                            current_probability + 0.12
                        ):

                            stable_class = best_class

                            stable_prediction = (
                                CLASS_NAMES[
                                    best_class
                                ].upper()
                            )

                            stable_confidence = (
                                best_confidence
                            )

                        else:

                            stable_confidence = (
                                current_probability
                            )

            except KeyboardInterrupt:

                print("\nPrediction interrupted. Stopping safely...")
                break

            except Exception as prediction_error:

                # Keep the previous stable prediction.
                # A single slow/bad ML frame must not kill
                # the workout application.
                print(
                    "\nModel prediction warning:",
                    prediction_error
                )

    # ========================================================
    # RUN ONLY THE COUNTER BELONGING TO THE
    # STABLE EXERCISE
    # ========================================================

    rep_count = 0
    stage = "WAIT"
    counter_info = "Waiting for exercise"

    if landmarks is not None:

        if stable_prediction in SUPPORTED_COUNTERS:

            rep_count, stage, counter_info = (
                update_counter(
                    stable_prediction,
                    landmarks,
                    frame.shape[1],
                    frame.shape[0]
                )
            )

        elif stable_prediction in (
            "PUSH_UP",
            "BACK"
        ):

            stage = "NOT READY"

            counter_info = (
                "Counter not added yet"
            )

        else:

            stage = "N/A"

    else:

        stage = "NO POSE"


    # ========================================================
    # UPDATE REAL-TIME TIMER + CALORIES
    # ========================================================

    current_time = time.time()

    live = update_real_time_calories(
        stable_prediction,
        current_time
    )

    total_calories_display = live["total_calories"]
    current_segment_calories = live["exercise_calories"]
    current_met = live["met"]
    current_duration_seconds = live["duration"]
    intensity = live["intensity"]

    # Show reps completed during the CURRENT exercise segment.
    if stable_prediction in SUPPORTED_COUNTERS:
        rep_count = live["reps"]

    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (720, 315),
        (0, 0, 0),
        -1
    )


    # --------------------------------------------------------
    # EXERCISE
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Exercise: {stable_prediction}",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
        (0, 255, 0),
        2
    )


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Confidence: {stable_confidence * 100:.1f}%",
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # REPS
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Reps: {rep_count}",
        (25, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )


    # --------------------------------------------------------
    # STAGE
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Stage: {stage}",
        (220, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )


    # --------------------------------------------------------
    # COUNTER INFORMATION
    # --------------------------------------------------------

    cv2.putText(
        frame,
        counter_info,
        (25, 137),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )


    # --------------------------------------------------------
    # BODY WEIGHT
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Weight: {body_weight:.1f} kg",
        (25, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )


    # --------------------------------------------------------
    # INTENSITY
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Intensity: {intensity.upper()}",
        (190, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )


    # --------------------------------------------------------
    # MET
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"MET: {current_met:.1f}",
        (400, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        1
    )


    # --------------------------------------------------------
    # DURATION
    # --------------------------------------------------------

    minutes = int(
        current_duration_seconds // 60
    )

    seconds = int(
        current_duration_seconds % 60
    )

    cv2.putText(
        frame,
        f"Time: {minutes:02d}:{seconds:02d}",
        (25, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # REP RATE
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Rate: {live['rate']:.1f} reps/min",
        (450, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )


    # --------------------------------------------------------
    # CURRENT EXERCISE CALORIES
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Exercise Calories: "
        f"{current_segment_calories:.2f} kcal",
        (220, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )


    # --------------------------------------------------------
    # TOTAL CALORIES
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"TOTAL: {total_calories_display:.2f} kcal",
        (25, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (0, 255, 0),
        2
    )


    # --------------------------------------------------------
    # BUFFER
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Buffer: "
        f"{len(feature_buffer)}/{WINDOW_SIZE}",
        (25, 295),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 200, 200),
        1
    )


    # --------------------------------------------------------
    # CONTROLS
    # --------------------------------------------------------

    cv2.putText(
        frame,
        "R: Reset   Q: Quit",
        (450, 295),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 200, 200),
        1
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Burn-Ex - Exercise + Reps + Calories",
        frame
    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


    if key == ord("r"):

        counter.reset()

        reset_calories()

        print(
            "\nAll rep counters and calories reset."
        )


# ============================================================
# FINALIZE CURRENT EXERCISE
# ============================================================

finalize_active_exercise(
    time.time()
)

# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 82)
print("                         BURN-EX FINAL SUMMARY")
print("=" * 82)
print(f"Body Weight : {body_weight:.1f} kg")
print()

if not exercise_sessions:

    print("No completed exercise session was recorded.")

else:

    for i, session in enumerate(
        exercise_sessions,
        start=1
    ):

        minutes = int(
            session["seconds"] // 60
        )

        seconds = int(
            session["seconds"] % 60
        )

        print(
            f"Exercise #{i}: "
            f"{session['exercise'].replace('_', ' ')}"
        )

        print(
            f"  Reps           : "
            f"{session['reps']}"
        )

        print(
            f"  Duration       : "
            f"{minutes:02d}:{seconds:02d}"
        )

        print(
            f"  Rep Rate       : "
            f"{session['rep_rate']:.2f} reps/min"
        )

        print(
            f"  Intensity      : "
            f"{session['intensity'].upper()}"
        )

        print(
            f"  MET            : "
            f"{session['met']:.2f}"
        )

        print(
            f"  Body Weight    : "
            f"{session['weight']:.1f} kg"
        )

        print(
            f"  FINAL CALORIES : "
            f"{session['calories']:.2f} kcal"
        )

        print("-" * 55)

total_seconds = sum(
    s["seconds"]
    for s in exercise_sessions
)

total_reps = sum(
    s["reps"]
    for s in exercise_sessions
)

final_total_calories = sum(
    s["calories"]
    for s in exercise_sessions
)

total_minutes = int(
    total_seconds // 60
)

remaining_seconds = int(
    total_seconds % 60
)

print()
print("=" * 82)
print("                         WORKOUT TOTAL")
print("=" * 82)

print(
    f"Total Active Time : "
    f"{total_minutes:02d}:"
    f"{remaining_seconds:02d}"
)

print(
    f"Total Reps        : "
    f"{total_reps}"
)

print(
    f"Body Weight       : "
    f"{body_weight:.1f} kg"
)

print(
    f"TOTAL CALORIES    : "
    f"{final_total_calories:.2f} kcal"
)

print("=" * 82)

print()
print("FINAL CALORIE FORMULA")
print("-" * 82)
print(
    "Calories = MET × 3.5 × body weight / 200 "
    "× duration(minutes)"
)
print(
    "Reps → rep rate → intensity → MET"
)
print(
    "Duration + MET + body weight → final calories"
)
print()
print(
    "Live calories are a running estimate."
)
print(
    "Final calories are recalculated after each completed "
    "exercise using its final duration and final rep rate."
)
print("=" * 82)
