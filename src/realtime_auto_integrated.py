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
# BURN-EX - AUTOMATIC INTEGRATED VERSION
# ============================================================
# Flow:
#
# Webcam
#   ↓
# MediaPipe Pose
#   ↓
# 132 features / frame
#   ↓
# Last 30 frames
#   ↓
# Burn-Ex Model 2
#   ↓
# Stable exercise
#   ↓
# Working rep counter
#
# Currently integrated:
#   SQUAT
#   BICEP_CURL
#   SHOULDER
#   ABS
#   TRICEP
#
# PUSH_UP / BACK:
#   detected by model, but counter is not available yet.
#
# Keyboard:
#   R = reset current counter
#   Q = quit
# ============================================================


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "models/burnex_model2_best.keras"
POSE_MODEL = "models/pose_landmarker_full.task"


# ============================================================
# MODEL SETTINGS
# ============================================================

NUM_FRAMES = 30
NUM_FEATURES = 132

PREDICT_EVERY = 3

SMOOTHING_SIZE = 3

SWITCH_MARGIN = 0.08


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
# SKELETON
# ============================================================

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),

    (11, 12),

    (11, 13), (13, 15),
    (12, 14), (14, 16),

    (11, 23), (12, 24), (23, 24),

    (23, 25), (25, 27),
    (24, 26), (26, 28),

    (27, 29), (27, 31),
    (28, 30), (28, 32)
]


# ============================================================
# ANGLE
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


# ============================================================
# TORSO ANGLE FOR ABS
# ============================================================

def calculate_torso_angle(
    left_shoulder,
    right_shoulder,
    left_hip,
    right_hip
):

    shoulder_x = (
        left_shoulder.x +
        right_shoulder.x
    ) / 2.0

    shoulder_y = (
        left_shoulder.y +
        right_shoulder.y
    ) / 2.0

    hip_x = (
        left_hip.x +
        right_hip.x
    ) / 2.0

    hip_y = (
        left_hip.y +
        right_hip.y
    ) / 2.0

    dx = shoulder_x - hip_x
    dy = shoulder_y - hip_y

    return math.degrees(
        math.atan2(dx, -dy)
    )


# ============================================================
# DRAW SKELETON
# ============================================================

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
# FEATURE EXTRACTION
# ============================================================

def extract_features(result):

    if len(result.pose_landmarks) == 0:

        return [0.0] * NUM_FEATURES

    landmarks = result.pose_landmarks[0]

    features = []

    for landmark in landmarks:

        features.extend([
            landmark.x,
            landmark.y,
            landmark.z,
            landmark.visibility
        ])

    if len(features) != NUM_FEATURES:

        return [0.0] * NUM_FEATURES

    return features


# ============================================================
# COUNTER STATE
# ============================================================

class CounterState:

    def __init__(self):

        self.reset()

    def reset(self):

        self.rep_count = 0

        # General
        self.stage = "WAIT"

        # Squat
        self.squat_smooth = None
        self.squat_down_count = 0
        self.squat_up_count = 0
        self.squat_last_rep = 0.0

        # Bicep
        self.bicep_stage = "down"

        # Shoulder
        self.shoulder_stage = "DOWN"
        self.shoulder_last_rep = 0.0

        # ABS
        self.abs_stage = "CENTER"
        self.abs_bend_count = 0
        self.abs_center_count = 0
        self.abs_history = deque(maxlen=2)

        # Tricep
        self.tricep_initialized = False
        self.tricep_stage = "WAIT"
        self.tricep_flex_count = 0
        self.tricep_extend_count = 0
        self.tricep_history = deque(maxlen=3)


# ============================================================
# THRESHOLDS FROM WORKING COUNTERS
# ============================================================

# Squat
SQUAT_DOWN_ANGLE = 135
SQUAT_UP_ANGLE = 160
SQUAT_CONFIRM_FRAMES = 2
SQUAT_COOLDOWN = 0.5
SQUAT_ALPHA = 0.35

# Bicep
BICEP_DOWN_ANGLE = 150
BICEP_UP_ANGLE = 60

# Shoulder
SHOULDER_UP_ANGLE = 100
SHOULDER_DOWN_ANGLE = 70
SHOULDER_COOLDOWN = 0.4

# ABS
ABS_BEND_ANGLE = 15
ABS_CENTER_ANGLE = 8
ABS_CONFIRM_FRAMES = 2

# Tricep
TRICEP_FLEX_THRESHOLD = 100
TRICEP_EXTEND_THRESHOLD = 130
TRICEP_MAX_ARM_DIFFERENCE = 40
TRICEP_CONFIRM_FRAMES = 1


# ============================================================
# MAIN
# ============================================================

print("=" * 70)
print("BURN-EX - AUTOMATIC INTEGRATED SYSTEM")
print("=" * 70)

print()
print("Loading Model 2...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model input :", model.input_shape)
print("Model output:", model.output_shape)

print()
print("Loading MediaPipe...")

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

landmarker = vision.PoseLandmarker.create_from_options(
    options
)

print("MediaPipe ready.")


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    landmarker.close()

    raise SystemExit

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# ============================================================
# MODEL BUFFER
# ============================================================

feature_buffer = deque(
    maxlen=NUM_FRAMES
)

probability_history = deque(
    maxlen=SMOOTHING_SIZE
)


# ============================================================
# EXERCISE STATE
# ============================================================

stable_class = None

stable_exercise = "COLLECTING"

stable_confidence = 0.0


counter = CounterState()


# ============================================================
# TIMING
# ============================================================

frame_number = 0
last_prediction_frame = 0
prediction_count = 0

start_time = time.perf_counter()
last_timestamp_ms = 0

fps = 0.0
fps_frames = 0
fps_start = time.perf_counter()


# ============================================================
# COUNTER EXERCISES
# ============================================================

SUPPORTED = {
    "abs",
    "bicep_curl",
    "shoulder",
    "squat",
    "tricep"
}


# ============================================================
# RESET COUNTER
# ============================================================

def reset_counter():

    global counter

    counter = CounterState()


# ============================================================
# UPDATE REP COUNTER
# ============================================================

def update_counter(
    exercise,
    landmarks
):

    global counter

    h = 480
    w = 640

    info = ""


    # ========================================================
    # SQUAT
    # ========================================================

    if exercise == "squat":

        hip = landmarks[23]
        knee = landmarks[25]
        ankle = landmarks[27]

        hip_point = (
            int(hip.x * w),
            int(hip.y * h)
        )

        knee_point = (
            int(knee.x * w),
            int(knee.y * h)
        )

        ankle_point = (
            int(ankle.x * w),
            int(ankle.y * h)
        )

        raw_angle = calculate_angle(
            hip_point,
            knee_point,
            ankle_point
        )

        if counter.squat_smooth is None:

            counter.squat_smooth = raw_angle

        else:

            counter.squat_smooth = (
                SQUAT_ALPHA * raw_angle
                +
                (1 - SQUAT_ALPHA) *
                counter.squat_smooth
            )

        angle = counter.squat_smooth

        if counter.stage == "WAIT":

            counter.stage = "UP"

        if counter.stage == "UP":

            counter.squat_up_count = 0

            if angle < SQUAT_DOWN_ANGLE:

                counter.squat_down_count += 1

            else:

                counter.squat_down_count = 0

            if counter.squat_down_count >= SQUAT_CONFIRM_FRAMES:

                counter.stage = "DOWN"

                counter.squat_down_count = 0

        elif counter.stage == "DOWN":

            counter.squat_down_count = 0

            if angle > SQUAT_UP_ANGLE:

                counter.squat_up_count += 1

            else:

                counter.squat_up_count = 0

            if counter.squat_up_count >= SQUAT_CONFIRM_FRAMES:

                now = time.time()

                if (
                    now -
                    counter.squat_last_rep
                    >=
                    SQUAT_COOLDOWN
                ):

                    counter.rep_count += 1

                    counter.squat_last_rep = now

                counter.stage = "UP"

                counter.squat_up_count = 0

        info = f"Knee: {angle:.1f}"


    # ========================================================
    # BICEP
    # ========================================================

    elif exercise == "bicep_curl":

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

            counter.rep_count += 1

        counter.stage = counter.bicep_stage.upper()

        info = f"Elbow: {angle:.1f}"


    # ========================================================
    # SHOULDER
    # ========================================================

    elif exercise == "shoulder":

        ls = landmarks[11]
        le = landmarks[13]
        lw = landmarks[15]

        rs = landmarks[12]
        re = landmarks[14]
        rw = landmarks[16]

        left_shoulder = (
            int(ls.x * w),
            int(ls.y * h)
        )

        left_elbow = (
            int(le.x * w),
            int(le.y * h)
        )

        left_wrist = (
            int(lw.x * w),
            int(lw.y * h)
        )

        right_shoulder = (
            int(rs.x * w),
            int(rs.y * h)
        )

        right_elbow = (
            int(re.x * w),
            int(re.y * h)
        )

        right_wrist = (
            int(rw.x * w),
            int(rw.y * h)
        )

        left_angle = calculate_angle(
            left_shoulder,
            left_elbow,
            left_wrist
        )

        right_angle = calculate_angle(
            right_shoulder,
            right_elbow,
            right_wrist
        )

        average = (
            left_angle +
            right_angle
        ) / 2.0

        if counter.shoulder_stage == "DOWN":

            if average >= SHOULDER_UP_ANGLE:

                counter.shoulder_stage = "UP"

        elif counter.shoulder_stage == "UP":

            if average <= SHOULDER_DOWN_ANGLE:

                now = time.time()

                if (
                    now -
                    counter.shoulder_last_rep
                    >=
                    SHOULDER_COOLDOWN
                ):

                    counter.rep_count += 1

                    counter.shoulder_last_rep = now

                counter.shoulder_stage = "DOWN"

        counter.stage = counter.shoulder_stage

        info = f"Arm: {average:.1f}"


    # ========================================================
    # ABS SIDE BEND
    # ========================================================

    elif exercise == "abs":

        raw_angle = calculate_torso_angle(
            landmarks[11],
            landmarks[12],
            landmarks[23],
            landmarks[24]
        )

        counter.abs_history.append(
            raw_angle
        )

        angle = (
            sum(counter.abs_history)
            /
            len(counter.abs_history)
        )

        if counter.abs_stage == "CENTER":

            if abs(angle) >= ABS_BEND_ANGLE:

                counter.abs_bend_count += 1

            else:

                counter.abs_bend_count = 0

            if (
                counter.abs_bend_count
                >=
                ABS_CONFIRM_FRAMES
            ):

                counter.abs_stage = "BENDING"

                counter.abs_bend_count = 0

        elif counter.abs_stage == "BENDING":

            if abs(angle) <= ABS_CENTER_ANGLE:

                counter.abs_center_count += 1

            else:

                counter.abs_center_count = 0

            if (
                counter.abs_center_count
                >=
                ABS_CONFIRM_FRAMES
            ):

                counter.rep_count += 1

                counter.abs_stage = "CENTER"

                counter.abs_center_count = 0

        counter.stage = counter.abs_stage

        info = f"Torso: {angle:.1f}"


    # ========================================================
    # TRICEP
    # ========================================================

    elif exercise == "tricep":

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

        average = (
            left_angle +
            right_angle
        ) / 2.0

        difference = abs(
            left_angle -
            right_angle
        )

        counter.tricep_history.append(
            average
        )

        smooth = (
            sum(counter.tricep_history)
            /
            len(counter.tricep_history)
        )

        synchronized = (
            difference <=
            TRICEP_MAX_ARM_DIFFERENCE
        )

        flexed = (
            smooth <=
            TRICEP_FLEX_THRESHOLD
            and
            synchronized
        )

        extended = (
            smooth >=
            TRICEP_EXTEND_THRESHOLD
            and
            synchronized
        )

        if not counter.tricep_initialized:

            if extended:

                counter.tricep_stage = "EXTENDED"

                counter.tricep_initialized = True

            elif flexed:

                counter.tricep_stage = "FLEXED"

                counter.tricep_initialized = True

        if counter.tricep_initialized:

            if counter.tricep_stage == "EXTENDED":

                if flexed:

                    counter.tricep_flex_count += 1

                else:

                    counter.tricep_flex_count = 0

                if (
                    counter.tricep_flex_count
                    >=
                    TRICEP_CONFIRM_FRAMES
                ):

                    counter.tricep_stage = "FLEXED"

                    counter.tricep_flex_count = 0

            elif counter.tricep_stage == "FLEXED":

                if extended:

                    counter.tricep_extend_count += 1

                else:

                    counter.tricep_extend_count = 0

                if (
                    counter.tricep_extend_count
                    >=
                    TRICEP_CONFIRM_FRAMES
                ):

                    counter.rep_count += 1

                    counter.tricep_stage = "EXTENDED"

                    counter.tricep_extend_count = 0

        counter.stage = counter.tricep_stage

        info = f"Elbow: {smooth:.1f}"


    else:

        info = "Counter unavailable"

        counter.stage = "N/A"


    return info


# ============================================================
# LOOP
# ============================================================

print()
print("Automatic exercise detection started.")
print("Press R to reset reps.")
print("Press Q to quit.")
print()


while True:

    ret, frame = cap.read()

    if not ret:

        print("Camera read error.")

        break

    frame = cv2.flip(frame, 1)

    frame = cv2.resize(
        frame,
        (640, 480)
    )

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    frame_number += 1

    timestamp_ms = int(
        (
            time.perf_counter()
            -
            start_time
        ) * 1000
    )

    if timestamp_ms <= last_timestamp_ms:

        timestamp_ms = last_timestamp_ms + 1

    last_timestamp_ms = timestamp_ms


    # ========================================================
    # MEDIAPIPE
    # ========================================================

    try:

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

    except Exception as e:

        print("MediaPipe error:", e)

        continue


    # ========================================================
    # POSE
    # ========================================================

    pose_detected = (
        len(result.pose_landmarks) > 0
    )


    landmarks = None

    if pose_detected:

        landmarks = result.pose_landmarks[0]

        draw_skeleton(
            frame,
            landmarks
        )


    # ========================================================
    # FEATURES
    # ========================================================

    features = extract_features(
        result
    )

    feature_buffer.append(
        features
    )


    # ========================================================
    # FPS
    # ========================================================

    fps_frames += 1

    elapsed = (
        time.perf_counter()
        -
        fps_start
    )

    if elapsed >= 1.0:

        fps = fps_frames / elapsed

        fps_frames = 0

        fps_start = time.perf_counter()


    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    if (
        len(feature_buffer) == NUM_FRAMES
        and
        frame_number -
        last_prediction_frame
        >=
        PREDICT_EVERY
    ):

        sequence = np.array(
            feature_buffer,
            dtype=np.float32
        )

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

        prediction_count += 1

        last_prediction_frame = frame_number


        # ====================================================
        # STABLE EXERCISE SELECTION
        # ====================================================

        if stable_class is None:

            stable_class = best_class

            stable_exercise = (
                CLASS_NAMES[
                    best_class
                ]
            )

            stable_confidence = (
                best_confidence
            )

            reset_counter()


        else:

            current_confidence = float(
                average_probabilities[
                    stable_class
                ]
            )


            # Same class
            if best_class == stable_class:

                stable_confidence = (
                    current_confidence
                )


            # New class
            else:

                if (
                    best_confidence
                    >
                    current_confidence
                    +
                    SWITCH_MARGIN
                ):

                    stable_class = best_class

                    stable_exercise = (
                        CLASS_NAMES[
                            best_class
                        ]
                    )

                    stable_confidence = (
                        best_confidence
                    )

                    # New exercise = new counter session
                    reset_counter()

                else:

                    stable_confidence = (
                        current_confidence
                    )


    # ========================================================
    # RUN ONLY THE SELECTED COUNTER
    # ========================================================

    if (
        pose_detected
        and
        stable_exercise in SUPPORTED
    ):

        info = update_counter(
            stable_exercise,
            landmarks
        )

    elif stable_exercise in (
        "push_up",
        "back"
    ):

        info = "Counter not available yet"

        counter.stage = "NOT READY"

    else:

        info = "Waiting for exercise"


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (630, 170),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        f"Exercise: {stable_exercise.upper()}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Confidence: "
        f"{stable_confidence * 100:.1f}%",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Reps: {counter.rep_count}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"Stage: {counter.stage}",
        (220, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        info,
        (20, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )


    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (430, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Buffer: {len(feature_buffer)}/30",
        (20, 158),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1
    )


    # ========================================================
    # POSE STATUS
    # ========================================================

    pose_text = (
        "POSE OK"
        if pose_detected
        else
        "NO POSE"
    )

    pose_color = (
        (0, 255, 0)
        if pose_detected
        else
        (0, 0, 255)
    )

    cv2.putText(
        frame,
        pose_text,
        (500, 158),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        pose_color,
        1
    )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "Burn-Ex - Automatic Exercise + Rep Counter",
        frame
    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break

    if key == ord("r"):

        reset_counter()


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

landmarker.close()


print()
print("=" * 70)
print("BURN-EX SESSION FINISHED")
print("=" * 70)
print(
    "Final exercise:",
    stable_exercise
)
print(
    "Final reps:",
    counter.rep_count
)
print(
    "Predictions:",
    prediction_count
)
print(
    "FPS:",
    f"{fps:.2f}"
)
print("=" * 70)