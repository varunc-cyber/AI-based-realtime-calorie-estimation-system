import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import math
import time
import csv
import os

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# BURN-EX - CALORIE DATA COLLECTION
#
# This file keeps the exercise-recognition stage and collects
# REAL movement features from MediaPipe.
#
#
# Press:
#   S = save the current exercise session to calorie_dataset.csv
#   R = reset the current session measurements
#   Q = quit
#
# One saved row = one exercise session.
# ============================================================


MODEL_PATH = r"C:\Users\kvgsa\Kongu h1\models\burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"

DATASET_PATH = "calorie_dataset.csv"

NUM_FRAMES = 30
NUM_FEATURES = 132
WINDOW_SIZE = 90

SMOOTHING_SIZE = 7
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


# ============================================================
# DATASET COLUMNS
# ============================================================

CSV_COLUMNS = [
    "exercise",
    "body_weight_kg",
    "duration_sec",
    "reps",
    "reps_per_min",

    "primary_angle_avg_deg",
    "primary_angle_min_deg",
    "primary_angle_max_deg",
    "primary_angle_rom_deg",

    "secondary_angle_avg_deg",
    "secondary_angle_min_deg",
    "secondary_angle_max_deg",
    "secondary_angle_rom_deg",

    "avg_angle_speed_deg_s",
    "peak_angle_speed_deg_s",

    "movement_intensity_deg_s",

    "target_calories"
]


# ============================================================
# LOAD MODELS
# ============================================================

print("=" * 70)
print("BURN-EX - CALORIE DATA COLLECTOR")
print("=" * 70)

print("\nLoading TensorFlow model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("TensorFlow model loaded.")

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

landmarker = vision.PoseLandmarker.create_from_options(options)

print("MediaPipe ready.")


# ============================================================
# HELPERS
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


def point(landmark, w, h):

    return (
        int(landmark.x * w),
        int(landmark.y * h)
    )


def ensure_csv():

    if not os.path.exists(DATASET_PATH):

        with open(
            DATASET_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS
            )

            writer.writeheader()


def reset_session():

    return {
        "exercise": None,
        "start_time": None,
        "last_feature_time": None,

        "primary_angles": [],
        "secondary_angles": [],

        "angle_speed_values": [],

        "last_primary": None,
        "last_secondary": None
    }


def get_angles(exercise, landmarks, w, h):

    """
    Returns the real MediaPipe joint angles used for the
    current exercise.

    primary_angle:
        main movement angle.

    secondary_angle:
        second useful angle where available.
    """

    if exercise == "SQUAT":

        hip = point(landmarks[23], w, h)
        knee = point(landmarks[25], w, h)
        ankle = point(landmarks[27], w, h)

        angle = calculate_angle(
            hip,
            knee,
            ankle
        )

        return angle, None


    if exercise == "BICEP_CURL":

        shoulder = point(landmarks[12], w, h)
        elbow = point(landmarks[14], w, h)
        wrist = point(landmarks[16], w, h)

        angle = calculate_angle(
            shoulder,
            elbow,
            wrist
        )

        return angle, None


    if exercise == "SHOULDER":

        left_angle = calculate_angle(
            point(landmarks[11], w, h),
            point(landmarks[13], w, h),
            point(landmarks[15], w, h)
        )

        right_angle = calculate_angle(
            point(landmarks[12], w, h),
            point(landmarks[14], w, h),
            point(landmarks[16], w, h)
        )

        return left_angle, right_angle


    if exercise == "TRICEP":

        left_angle = calculate_angle(
            point(landmarks[11], w, h),
            point(landmarks[13], w, h),
            point(landmarks[15], w, h)
        )

        right_angle = calculate_angle(
            point(landmarks[12], w, h),
            point(landmarks[14], w, h),
            point(landmarks[16], w, h)
        )

        return left_angle, right_angle


    if exercise == "ABS":

        torso_angle = calculate_torso_angle(
            landmarks[11],
            landmarks[12],
            landmarks[23],
            landmarks[24]
        )

        return torso_angle, None


    return None, None


def safe_mean(values):

    if not values:
        return 0.0

    return float(np.mean(values))


def safe_min(values):

    if not values:
        return 0.0

    return float(np.min(values))


def safe_max(values):

    if not values:
        return 0.0

    return float(np.max(values))


def calculate_session_row(session, body_weight, reps):

    exercise = session["exercise"]

    duration = 0.0

    if session["start_time"] is not None:
        duration = max(
            0.0,
            time.time() - session["start_time"]
        )

    primary = session["primary_angles"]
    secondary = session["secondary_angles"]

    primary_avg = safe_mean(primary)
    primary_min = safe_min(primary)
    primary_max = safe_max(primary)
    primary_rom = (
        primary_max - primary_min
        if primary
        else 0.0
    )

    secondary_avg = safe_mean(secondary)
    secondary_min = safe_min(secondary)
    secondary_max = safe_max(secondary)
    secondary_rom = (
        secondary_max - secondary_min
        if secondary
        else 0.0
    )

    speed_values = session["angle_speed_values"]

    avg_speed = safe_mean(speed_values)
    peak_speed = safe_max(speed_values)

    # Movement intensity is derived from REAL measured angular
    # velocity, not an invented number.
    movement_intensity = avg_speed

    reps_per_min = 0.0

    if duration > 0:
        reps_per_min = reps / (duration / 60.0)

    row = {
        "exercise": exercise,
        "body_weight_kg": round(body_weight, 2),
        "duration_sec": round(duration, 3),
        "reps": int(reps),
        "reps_per_min": round(reps_per_min, 3),

        "primary_angle_avg_deg": round(primary_avg, 3),
        "primary_angle_min_deg": round(primary_min, 3),
        "primary_angle_max_deg": round(primary_max, 3),
        "primary_angle_rom_deg": round(primary_rom, 3),

        "secondary_angle_avg_deg": round(secondary_avg, 3),
        "secondary_angle_min_deg": round(secondary_min, 3),
        "secondary_angle_max_deg": round(secondary_max, 3),
        "secondary_angle_rom_deg": round(secondary_rom, 3),

        "avg_angle_speed_deg_s": round(avg_speed, 3),
        "peak_angle_speed_deg_s": round(peak_speed, 3),

        "movement_intensity_deg_s": round(
            movement_intensity,
            3
        ),

        # IMPORTANT:
        # No fake/random target is written here.
        # We will calculate/attach the calorie target separately.
        "target_calories": ""
    }

    return row


def append_row(row):

    ensure_csv()

    with open(
        DATASET_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        writer.writerow(row)


# ============================================================
# COUNTER STATE
# ============================================================

class CounterState:

    def __init__(self):
        self.reset()

    def reset(self):

        # Squat
        self.squat_rep = 0
        self.squat_stage = "UP"
        self.squat_down_counter = 0
        self.squat_up_counter = 0
        self.squat_last_rep_time = 0.0
        self.squat_smooth = None

        # Bicep
        self.bicep_rep = 0
        self.bicep_stage = "down"

        # Shoulder
        self.shoulder_rep = 0
        self.shoulder_stage = "DOWN"
        self.shoulder_last_rep_time = 0.0

        # Abs
        self.abs_rep = 0
        self.abs_stage = "CENTER"
        self.abs_bend_counter = 0
        self.abs_center_counter = 0
        self.abs_history = deque(maxlen=2)

        # Tricep
        self.tricep_rep = 0
        self.tricep_stage = "WAIT"
        self.tricep_initialized = False
        self.tricep_flex_counter = 0
        self.tricep_extend_counter = 0
        self.tricep_history = deque(maxlen=3)


counter = CounterState()


# ============================================================
# WORKING COUNTER SETTINGS
# ============================================================

SQUAT_DOWN_ANGLE = 135
SQUAT_UP_ANGLE = 160
SQUAT_CONFIRM_FRAMES = 2
SQUAT_COOLDOWN = 0.5
SQUAT_ALPHA = 0.35

BICEP_DOWN_ANGLE = 150
BICEP_UP_ANGLE = 60

SHOULDER_UP_ANGLE = 100
SHOULDER_DOWN_ANGLE = 70
SHOULDER_COOLDOWN = 0.4

ABS_BEND_ANGLE = 15
ABS_CENTER_ANGLE = 8
ABS_CONFIRM_FRAMES = 2

TRICEP_FLEX_THRESHOLD = 100
TRICEP_EXTEND_THRESHOLD = 130
TRICEP_MAX_ARM_DIFFERENCE = 40
TRICEP_CONFIRM_FRAMES = 1


# ============================================================
# COUNTERS
# ============================================================

def update_squat(landmarks, w, h):

    angle = calculate_angle(
        point(landmarks[23], w, h),
        point(landmarks[25], w, h),
        point(landmarks[27], w, h)
    )

    if counter.squat_smooth is None:
        counter.squat_smooth = angle
    else:
        counter.squat_smooth = (
            SQUAT_ALPHA * angle
            +
            (1 - SQUAT_ALPHA) *
            counter.squat_smooth
        )

    angle = counter.squat_smooth
    now = time.time()

    if counter.squat_stage == "UP":

        if angle < SQUAT_DOWN_ANGLE:
            counter.squat_down_counter += 1
        else:
            counter.squat_down_counter = 0

        if counter.squat_down_counter >= SQUAT_CONFIRM_FRAMES:
            counter.squat_stage = "DOWN"
            counter.squat_down_counter = 0

    elif counter.squat_stage == "DOWN":

        if angle > SQUAT_UP_ANGLE:
            counter.squat_up_counter += 1
        else:
            counter.squat_up_counter = 0

        if counter.squat_up_counter >= SQUAT_CONFIRM_FRAMES:

            if (
                now - counter.squat_last_rep_time
                >= SQUAT_COOLDOWN
            ):
                counter.squat_rep += 1
                counter.squat_last_rep_time = now

            counter.squat_stage = "UP"
            counter.squat_up_counter = 0

    return counter.squat_rep, counter.squat_stage


def update_bicep(landmarks, w, h):

    angle = calculate_angle(
        point(landmarks[12], w, h),
        point(landmarks[14], w, h),
        point(landmarks[16], w, h)
    )

    if angle > BICEP_DOWN_ANGLE:
        counter.bicep_stage = "down"

    if (
        angle < BICEP_UP_ANGLE
        and counter.bicep_stage == "down"
    ):
        counter.bicep_stage = "up"
        counter.bicep_rep += 1

    return counter.bicep_rep, counter.bicep_stage.upper()


def update_shoulder(landmarks, w, h):

    left_angle = calculate_angle(
        point(landmarks[11], w, h),
        point(landmarks[13], w, h),
        point(landmarks[15], w, h)
    )

    right_angle = calculate_angle(
        point(landmarks[12], w, h),
        point(landmarks[14], w, h),
        point(landmarks[16], w, h)
    )

    average = (left_angle + right_angle) / 2.0

    now = time.time()

    if counter.shoulder_stage == "DOWN":

        if average >= SHOULDER_UP_ANGLE:
            counter.shoulder_stage = "UP"

    elif counter.shoulder_stage == "UP":

        if average <= SHOULDER_DOWN_ANGLE:

            if (
                now - counter.shoulder_last_rep_time
                >= SHOULDER_COOLDOWN
            ):
                counter.shoulder_rep += 1
                counter.shoulder_last_rep_time = now

            counter.shoulder_stage = "DOWN"

    return counter.shoulder_rep, counter.shoulder_stage


def update_abs(landmarks):

    angle = calculate_torso_angle(
        landmarks[11],
        landmarks[12],
        landmarks[23],
        landmarks[24]
    )

    counter.abs_history.append(angle)

    smooth = (
        sum(counter.abs_history)
        /
        len(counter.abs_history)
    )

    if counter.abs_stage == "CENTER":

        if abs(smooth) >= ABS_BEND_ANGLE:
            counter.abs_bend_counter += 1
        else:
            counter.abs_bend_counter = 0

        if counter.abs_bend_counter >= ABS_CONFIRM_FRAMES:
            counter.abs_stage = "BENDING"
            counter.abs_bend_counter = 0

    elif counter.abs_stage == "BENDING":

        if abs(smooth) <= ABS_CENTER_ANGLE:
            counter.abs_center_counter += 1
        else:
            counter.abs_center_counter = 0

        if counter.abs_center_counter >= ABS_CONFIRM_FRAMES:
            counter.abs_rep += 1
            counter.abs_stage = "CENTER"
            counter.abs_center_counter = 0

    return counter.abs_rep, counter.abs_stage


def update_tricep(landmarks, w, h):

    left_angle = calculate_angle(
        point(landmarks[11], w, h),
        point(landmarks[13], w, h),
        point(landmarks[15], w, h)
    )

    right_angle = calculate_angle(
        point(landmarks[12], w, h),
        point(landmarks[14], w, h),
        point(landmarks[16], w, h)
    )

    average = (left_angle + right_angle) / 2.0
    difference = abs(left_angle - right_angle)

    counter.tricep_history.append(average)

    smooth = (
        sum(counter.tricep_history)
        /
        len(counter.tricep_history)
    )

    synchronized = (
        difference <= TRICEP_MAX_ARM_DIFFERENCE
    )

    flexed = (
        smooth <= TRICEP_FLEX_THRESHOLD
        and synchronized
    )

    extended = (
        smooth >= TRICEP_EXTEND_THRESHOLD
        and synchronized
    )

    if not counter.tricep_initialized:

        if extended:
            counter.tricep_stage = "EXTENDED"
            counter.tricep_initialized = True

        elif flexed:
            counter.tricep_stage = "FLEXED"
            counter.tricep_initialized = True

    if (
        counter.tricep_initialized
        and counter.tricep_stage == "EXTENDED"
    ):

        if flexed:
            counter.tricep_flex_counter += 1
        else:
            counter.tricep_flex_counter = 0

        if counter.tricep_flex_counter >= TRICEP_CONFIRM_FRAMES:

            counter.tricep_stage = "FLEXED"
            counter.tricep_flex_counter = 0

    elif (
        counter.tricep_initialized
        and counter.tricep_stage == "FLEXED"
    ):

        if extended:
            counter.tricep_extend_counter += 1
        else:
            counter.tricep_extend_counter = 0

        if counter.tricep_extend_counter >= TRICEP_CONFIRM_FRAMES:

            counter.tricep_rep += 1
            counter.tricep_stage = "EXTENDED"
            counter.tricep_extend_counter = 0

    return counter.tricep_rep, counter.tricep_stage


def get_reps(exercise):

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


def update_counter(exercise, landmarks, w, h):

    if exercise == "SQUAT":
        reps, stage = update_squat(
            landmarks, w, h
        )

    elif exercise == "BICEP_CURL":
        reps, stage = update_bicep(
            landmarks, w, h
        )

    elif exercise == "SHOULDER":
        reps, stage = update_shoulder(
            landmarks, w, h
        )

    elif exercise == "ABS":
        reps, stage = update_abs(
            landmarks
        )

    elif exercise == "TRICEP":
        reps, stage = update_tricep(
            landmarks, w, h
        )

    else:
        return 0, "N/A"

    return reps, stage


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")
    landmarker.close()
    raise SystemExit


# ============================================================
# USER BODY WEIGHT
# ============================================================

while True:

    weight_text = input(
        "\nEnter body weight in kg: "
    ).strip()

    try:

        body_weight = float(weight_text)

        if body_weight > 0:
            break

    except ValueError:
        pass

    print("Please enter a valid positive number.")


ensure_csv()

print("\nData collector started.")
print("Do ONE exercise continuously.")
print("S = save session")
print("R = reset session")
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


# ============================================================
# SESSION STATE
# ============================================================

session = reset_session()

last_frame_time = None


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read camera.")
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    now = time.time()

    # --------------------------------------------------------
    # RGB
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
        result = landmarker.detect(mp_image)

    except Exception as e:
        print("MediaPipe error:", e)
        continue

    landmarks = None

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]

        # ----------------------------------------------------
        # MODEL FEATURES
        # ----------------------------------------------------

        frame_features = []

        for landmark in landmarks:

            frame_features.extend([
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility
            ])

        if len(frame_features) == NUM_FEATURES:
            feature_buffer.append(frame_features)

        # ----------------------------------------------------
        # SKELETON
        # ----------------------------------------------------

        for start_idx, end_idx in [
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
            (11, 23),
            (12, 24),
            (23, 24),
            (23, 25),
            (25, 27),
            (24, 26),
            (26, 28)
        ]:

            p1 = point(
                landmarks[start_idx],
                w,
                h
            )

            p2 = point(
                landmarks[end_idx],
                w,
                h
            )

            cv2.line(
                frame,
                p1,
                p2,
                (0, 255, 0),
                2
            )

        for landmark in landmarks:

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            if (
                0 <= x < w
                and
                0 <= y < h
            ):

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )


    # ========================================================
    # EXERCISE RECOGNITION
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

                stable_prediction = (
                    CLASS_NAMES[best_class].upper()
                )

                stable_confidence = best_confidence

            elif stable_class == 7:

                if best_confidence >= 0.50:

                    stable_class = best_class

                    stable_prediction = (
                        CLASS_NAMES[best_class].upper()
                    )

                    stable_confidence = best_confidence

            else:

                current_probability = float(
                    average_probabilities[stable_class]
                )

                if (
                    best_class != stable_class
                    and
                    best_confidence >
                    current_probability + 0.12
                ):

                    stable_class = best_class

                    stable_prediction = (
                        CLASS_NAMES[best_class].upper()
                    )

                    stable_confidence = best_confidence

                else:

                    stable_confidence = current_probability


    # ========================================================
    # SESSION EXERCISE LOCK
    #
    # We don't mix two exercises into one dataset row.
    # ========================================================

    supported = {
        "ABS",
        "BICEP_CURL",
        "SHOULDER",
        "SQUAT",
        "TRICEP"
    }

    if (
        landmarks is not None
        and
        stable_prediction in supported
    ):

        if session["exercise"] is None:

            session["exercise"] = stable_prediction
            session["start_time"] = now
            session["last_feature_time"] = now

        elif (
            stable_prediction != session["exercise"]
        ):

            # Do not silently mix exercises.
            # The user must reset before starting another exercise.
            pass

        if stable_prediction == session["exercise"]:

            # ------------------------------------------------
            # REP COUNTER
            # ------------------------------------------------

            reps, stage = update_counter(
                session["exercise"],
                landmarks,
                w,
                h
            )

            # ------------------------------------------------
            # REAL MOVEMENT FEATURES
            # ------------------------------------------------

            primary, secondary = get_angles(
                session["exercise"],
                landmarks,
                w,
                h
            )

            if primary is not None:

                session["primary_angles"].append(
                    float(primary)
                )

            if secondary is not None:

                session["secondary_angles"].append(
                    float(secondary)
                )

            # ------------------------------------------------
            # ANGULAR SPEED
            #
            # Calculated from actual frame-to-frame
            # angle changes.
            # ------------------------------------------------

            dt = 0.0

            if session["last_feature_time"] is not None:

                dt = (
                    now -
                    session["last_feature_time"]
                )

            if (
                primary is not None
                and
                session["last_primary"] is not None
                and
                dt > 0
            ):

                speed = abs(
                    float(primary)
                    -
                    float(session["last_primary"])
                ) / dt

                # Ignore impossible spikes caused by a
                # single bad pose frame.
                if speed <= 1000:

                    session["angle_speed_values"].append(
                        speed
                    )

            if primary is not None:
                session["last_primary"] = primary

            session["last_feature_time"] = now

    else:

        reps = 0
        stage = "WAIT"


    # ========================================================
    # DISPLAY DATA
    # ========================================================

    session_reps = 0

    if session["exercise"] is not None:
        session_reps = get_reps(
            session["exercise"]
        )

    session_duration = 0.0

    if session["start_time"] is not None:

        session_duration = max(
            0,
            now - session["start_time"]
        )

    cv2.rectangle(
        frame,
        (10, 10),
        (760, 225),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Detected: {stable_prediction}",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {stable_confidence * 100:.1f}%",
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"Session: {session['exercise'] or 'NOT STARTED'}",
        (25, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"Reps: {session_reps}",
        (25, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Stage: {stage}",
        (180, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Duration: {session_duration:.1f} sec",
        (25, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"Weight: {body_weight:.1f} kg",
        (260, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "S: Save Session   R: Reset   Q: Quit",
        (25, 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 200, 200),
        1
    )

    if (
        session["exercise"] is not None
        and
        stable_prediction != session["exercise"]
        and
        stable_prediction in supported
    ):

        cv2.putText(
            frame,
            "Press R before changing exercise",
            (400, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 165, 255),
            1
        )

    cv2.imshow(
        "Burn-Ex - Calorie Data Collector",
        frame
    )


    # ========================================================
    # KEYS
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


    # --------------------------------------------------------
    # RESET
    # --------------------------------------------------------

    if key == ord("r"):

        counter.reset()

        session = reset_session()

        print("\nSession reset.")


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    if key == ord("s"):

        if session["exercise"] is None:

            print(
                "\nCannot save: "
                "no supported exercise session."
            )

            continue

        reps = get_reps(
            session["exercise"]
        )

        if reps <= 0:

            print(
                "\nCannot save: "
                "perform at least one valid rep."
            )

            continue

        row = calculate_session_row(
            session,
            body_weight,
            reps
        )

        append_row(row)

        print("\n" + "=" * 60)
        print("SESSION SAVED")
        print("=" * 60)

        for key_name, value in row.items():
            print(f"{key_name}: {value}")

        print(
            f"\nSaved to: {DATASET_PATH}"
        )

        print(
            "target_calories is intentionally blank."
        )

        print(
            "We will add the calorie reference "
            "target in the next step."
        )

        print("=" * 60)

        # Start a completely new session after saving.
        counter.reset()
        session = reset_session()


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print("\nData collector stopped.")
print(f"Dataset file: {DATASET_PATH}")