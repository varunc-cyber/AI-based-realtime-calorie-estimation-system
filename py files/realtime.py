import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from collections import deque


# ============================================================
# BURN-EX MODEL 2
# STABLE REAL-TIME EXERCISE RECOGNITION
# ============================================================


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "burnex_model2_best.keras"
POSE_MODEL = "pose_landmarker_full.task"


# ============================================================
# MODEL SETTINGS
# ============================================================

NUM_FRAMES = 30
NUM_FEATURES = 132

# Live window
# We collect 90 live frames and select 30 frames
WINDOW_SIZE = 90


# ============================================================
# STABILITY SETTINGS
# ============================================================

# Number of recent model predictions used for smoothing
SMOOTHING_SIZE = 7

# OTHER must be reasonably strong before we allow
# the prediction to change to OTHER.
OTHER_THRESHOLD = 0.65

# Minimum number of predictions required before
# changing from an exercise to OTHER.
OTHER_REQUIRED_COUNT = 4


# ============================================================
# CLASS NAMES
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
# MEDIAPIPE SKELETON CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [

    # Face
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),

    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),

    # Upper body
    (11, 12),

    # Left arm
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),

    # Right arm
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),

    # Torso / legs
    (11, 23),
    (12, 24),
    (23, 24),

    # Left leg
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),

    # Right leg
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),

    # Feet
    (29, 31),
    (30, 32)
]


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 65)
print("BURN-EX MODEL 2 - STABLE REAL-TIME")
print("=" * 65)

print("\nLoading TensorFlow model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")

print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)


# ============================================================
# LOAD MEDIAPIPE
# SAME SETTINGS USED DURING FEATURE EXTRACTION
# ============================================================

print("\nLoading MediaPipe Pose Landmarker...")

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
# FEATURE BUFFER
# ============================================================

feature_buffer = deque(
    maxlen=WINDOW_SIZE
)


# ============================================================
# PREDICTION PROBABILITY BUFFER
# ============================================================

# Stores recent probability vectors.
#
# Example:
#
# prediction 1:
# shoulder = 0.55
# other    = 0.40
#
# prediction 2:
# shoulder = 0.60
# other    = 0.35
#
# ...
#
# We average them instead of trusting one prediction.

probability_history = deque(
    maxlen=SMOOTHING_SIZE
)


# ============================================================
# STABLE PREDICTION VARIABLES
# ============================================================

stable_class = None

stable_prediction = "COLLECTING..."

stable_confidence = 0.0


# ============================================================
# OTHER COUNTER
# ============================================================

other_counter = 0


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Webcam could not be opened.")

    landmarker.close()

    raise SystemExit


print("\nWebcam started.")

print("==============================================")
print("REAL-TIME EXERCISE RECOGNITION")
print("==============================================")
print("Exercises:")
print("  ABS")
print("  BACK")
print("  BICEP CURL")
print("  PUSH UP")
print("  SHOULDER")
print("  SQUAT")
print("  TRICEP")
print("  OTHER")
print()
print("Perform ONE exercise continuously.")
print("Press Q to quit.")


# ============================================================
# FRAME COUNTER
# ============================================================

frame_count = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # ========================================================
    # READ WEBCAM
    # ========================================================

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Could not read webcam frame.")

        break


    frame_count += 1


    # ========================================================
    # BGR -> RGB
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # ========================================================
    # MEDIAPIPE IMAGE
    # ========================================================

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    # ========================================================
    # POSE DETECTION
    # ========================================================

    try:

        result = landmarker.detect(
            mp_image
        )

    except Exception as e:

        print("MediaPipe error:", e)

        # Same behavior as training
        frame_features = [
            0.0
        ] * NUM_FEATURES

        feature_buffer.append(
            frame_features
        )

        continue


    # ========================================================
    # CREATE 132 FEATURES
    # ========================================================

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]

        frame_features = []


        # ----------------------------------------------------
        # 33 landmarks × 4 values
        #
        # x
        # y
        # z
        # visibility
        #
        # = 132 features
        # ----------------------------------------------------

        for landmark in landmarks:

            frame_features.extend([
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility
            ])


        # ----------------------------------------------------
        # SAFETY CHECK
        # ----------------------------------------------------

        if len(frame_features) != NUM_FEATURES:

            frame_features = [
                0.0
            ] * NUM_FEATURES


        # ====================================================
        # DRAW SKELETON LINES
        # ====================================================

        h, w, _ = frame.shape


        for start_idx, end_idx in POSE_CONNECTIONS:

            start_landmark = landmarks[start_idx]

            end_landmark = landmarks[end_idx]


            x1 = int(
                start_landmark.x * w
            )

            y1 = int(
                start_landmark.y * h
            )

            x2 = int(
                end_landmark.x * w
            )

            y2 = int(
                end_landmark.y * h
            )


            if (
                0 <= x1 < w
                and
                0 <= y1 < h
                and
                0 <= x2 < w
                and
                0 <= y2 < h
            ):

                cv2.line(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )


        # ====================================================
        # DRAW LANDMARK DOTS
        # ====================================================

        for landmark in landmarks:

            x = int(
                landmark.x * w
            )

            y = int(
                landmark.y * h
            )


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


    else:

        # ====================================================
        # NO POSE DETECTED
        # ====================================================

        frame_features = [
            0.0
        ] * NUM_FEATURES


    # ========================================================
    # ADD FRAME TO BUFFER
    # ========================================================

    feature_buffer.append(
        frame_features
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    if len(feature_buffer) == WINDOW_SIZE:

        # ----------------------------------------------------
        # Convert 90 frames to numpy
        # ----------------------------------------------------

        window = np.array(
            feature_buffer,
            dtype=np.float32
        )


        # ----------------------------------------------------
        # Select exactly 30 evenly spaced frames
        #
        # 90 frames -> 30 frames
        # ----------------------------------------------------

        indices = np.linspace(
            0,
            WINDOW_SIZE - 1,
            NUM_FRAMES
        ).astype(int)


        sequence = window[
            indices
        ]


        # ----------------------------------------------------
        # Safety check
        # ----------------------------------------------------

        if sequence.shape != (
            NUM_FRAMES,
            NUM_FEATURES
        ):

            continue


        # ----------------------------------------------------
        # Add batch dimension
        #
        # (30,132)
        #
        # ->
        #
        # (1,30,132)
        # ----------------------------------------------------

        model_input = np.expand_dims(
            sequence,
            axis=0
        )


        # ====================================================
        # MODEL PREDICTION
        # ====================================================

        predictions = model.predict(
            model_input,
            verbose=0
        )


        probabilities = predictions[0]


        # ====================================================
        # STORE PROBABILITIES
        # ====================================================

        probability_history.append(
            probabilities.copy()
        )


        # ====================================================
        # AVERAGE RECENT PREDICTIONS
        # ====================================================

        average_probabilities = np.mean(
            np.array(
                probability_history
            ),
            axis=0
        )


        # ====================================================
        # BEST CLASS AFTER SMOOTHING
        # ====================================================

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


        # ====================================================
        # SPECIAL HANDLING FOR "OTHER"
        # ====================================================

        other_probability = float(
            average_probabilities[7]
        )


        if best_class == 7:

            # Model wants OTHER
            # but don't immediately switch.

            if (
                other_probability >= OTHER_THRESHOLD
            ):

                other_counter += 1

            else:

                other_counter = 0


            # ----------------------------------------------
            # Only switch to OTHER after several
            # consecutive strong predictions.
            # ----------------------------------------------

            if (
                other_counter >= OTHER_REQUIRED_COUNT
            ):

                stable_class = 7

                stable_prediction = "OTHER"

                stable_confidence = (
                    other_probability
                )


        else:

            # =================================================
            # AN EXERCISE IS CURRENTLY THE BEST CLASS
            # =================================================

            other_counter = 0


            # ----------------------------------------------
            # If no stable class yet, accept it.
            # ----------------------------------------------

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


            # ----------------------------------------------
            # If currently OTHER:
            #
            # We can return to an exercise when that
            # exercise has strong average probability.
            # ----------------------------------------------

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


            # ----------------------------------------------
            # Currently doing an exercise.
            #
            # Don't allow tiny probability changes
            # to constantly switch exercises.
            # ----------------------------------------------

            else:

                current_probability = float(
                    average_probabilities[
                        stable_class
                    ]
                )


                # Change only if the new class is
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

                    # Keep current exercise stable
                    stable_confidence = (
                        current_probability
                    )


        # ====================================================
        # PRINT MODEL PROBABILITIES
        # ====================================================

        # Print approximately every 90 webcam frames

        if frame_count % WINDOW_SIZE == 0:

            print("\n")
            print("=" * 60)
            print("SMOOTHED MODEL PREDICTION")
            print("=" * 60)

            for name, probability in zip(
                CLASS_NAMES,
                average_probabilities
            ):

                print(
                    f"{name:12s}: "
                    f"{probability * 100:6.2f}%"
                )


            print("-" * 60)

            print(
                "STABLE PREDICTION:",
                stable_prediction
            )

            print(
                "STABLE CONFIDENCE:",
                f"{stable_confidence * 100:.2f}%"
            )

            print(
                "OTHER COUNTER:",
                other_counter,
                "/",
                OTHER_REQUIRED_COUNT
            )

            print("=" * 60)


    # ========================================================
    # DISPLAY PANEL
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (650, 135),
        (0, 0, 0),
        -1
    )


    # ========================================================
    # EXERCISE NAME
    # ========================================================

    cv2.putText(
        frame,
        f"Exercise: {stable_prediction}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )


    # ========================================================
    # CONFIDENCE
    # ========================================================

    cv2.putText(
        frame,
        f"Confidence: "
        f"{stable_confidence * 100:.1f}%",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # ========================================================
    # BUFFER
    # ========================================================

    cv2.putText(
        frame,
        f"Buffer: "
        f"{len(feature_buffer)}/{WINDOW_SIZE}",
        (20, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


    # ========================================================
    # SKELETON STATUS
    # ========================================================

    cv2.putText(
        frame,
        "Stable prediction mode",
        (400, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Burn-Ex Real-Time Exercise Recognition",
        frame
    )


    # ========================================================
    # Q = QUIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

landmarker.close()

print("\nProgram stopped.")