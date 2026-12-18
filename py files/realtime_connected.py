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
# ============================================================

MODEL_PATH = "models/burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"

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
        result = landmarker.detect(mp_image)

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

            rep_count, stage, counter_info = update_counter(
                stable_prediction,
                landmarks,
                frame.shape[1],
                frame.shape[0]
            )

        elif stable_prediction in ("PUSH_UP", "BACK"):
            stage = "NOT READY"
            counter_info = "Counter not added yet"

        else:
            stage = "N/A"

    else:
        stage = "NO POSE"


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (720, 185),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Exercise: {stable_prediction}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {stable_confidence * 100:.1f}%",
        (25, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Reps: {rep_count}",
        (25, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Stage: {stage}",
        (220, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        counter_info,
        (25, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"Buffer: {len(feature_buffer)}/{WINDOW_SIZE}",
        (25, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1
    )

    cv2.putText(
        frame,
        "R: Reset   Q: Quit",
        (450, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1
    )

    cv2.imshow(
        "Burn-Ex - Exercise Recognition + Rep Counter",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("r"):
        counter.reset()
        print("\nAll rep counters reset.")


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print("\nProgram stopped.")
print("=" * 60)
print("FINAL COUNTS")
print("=" * 60)
print("Squat   :", counter.squat_rep)
print("Bicep   :", counter.bicep_rep)
print("Shoulder:", counter.shoulder_rep)
print("Abs     :", counter.abs_rep)
print("Tricep  :", counter.tricep_rep)