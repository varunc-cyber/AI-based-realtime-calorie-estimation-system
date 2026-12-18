import cv2
import mediapipe as mp
import math
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# BURN-EX - TRICEP REP COUNTER
# ============================================================

POSE_MODEL = "pose_landmarker_full.task"


# ============================================================
# SETTINGS
# ============================================================

# Your actual flexed values:
# Left  ~40
# Right ~34
#
# Your actual extended values:
# Left  ~143
# Right ~146

FLEX_THRESHOLD = 100
EXTEND_THRESHOLD = 130

# Maximum difference allowed between arms
MAX_ARM_DIFFERENCE = 40

# Number of frames needed for confirmation
CONFIRM_FRAMES = 1

# Smoothing
SMOOTHING_FRAMES = 3


# ============================================================
# FULL BODY SKELETON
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

    # Shoulders
    (11, 12),

    # Left arm
    (11, 13),
    (13, 15),

    # Right arm
    (12, 14),
    (14, 16),

    # Torso
    (11, 23),
    (12, 24),
    (23, 24),

    # Left leg
    (23, 25),
    (25, 27),

    # Right leg
    (24, 26),
    (26, 28),

    # Feet
    (27, 29),
    (27, 31),
    (28, 30),
    (28, 32)
]


# ============================================================
# ANGLE FUNCTION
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


# ============================================================
# MEDIAPIPE
# ============================================================

print()
print("=" * 70)
print("BURN-EX - TRICEP REP COUNTER")
print("=" * 70)

print("Loading MediaPipe...")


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


print("MediaPipe loaded.")
print()


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Webcam could not be opened.")

    landmarker.close()

    raise SystemExit


# ============================================================
# VARIABLES
# ============================================================

rep_count = 0

stage = "WAIT"


left_angle = 0.0
right_angle = 0.0

average_angle = 0.0

raw_average = 0.0

arm_difference = 0.0


# ============================================================
# ANGLE SMOOTHING
# ============================================================

angle_history = deque(
    maxlen=SMOOTHING_FRAMES
)


# ============================================================
# CONFIRMATION
# ============================================================

flex_counter = 0
extend_counter = 0


# ============================================================
# INITIALIZATION
# ============================================================

initialized = False


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Camera read error.")

        break


    # ========================================================
    # MIRROR
    # ========================================================

    frame = cv2.flip(
        frame,
        1
    )


    # ========================================================
    # RGB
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
    # DETECT POSE
    # ========================================================

    try:

        result = landmarker.detect(
            mp_image
        )

    except Exception as e:

        print(
            "MediaPipe error:",
            e
        )

        continue


    # ========================================================
    # POSE FOUND
    # ========================================================

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]

        h, w, _ = frame.shape


        # ====================================================
        # DRAW SKELETON
        # ====================================================

        for start_idx, end_idx in POSE_CONNECTIONS:

            start = landmarks[start_idx]
            end = landmarks[end_idx]

            x1 = int(start.x * w)
            y1 = int(start.y * h)

            x2 = int(end.x * w)
            y2 = int(end.y * h)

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
                    3
                )


        # ====================================================
        # DRAW LANDMARKS
        # ====================================================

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
                    5,
                    (0, 255, 0),
                    -1
                )


        # ====================================================
        # LEFT ARM
        #
        # 11 = shoulder
        # 13 = elbow
        # 15 = wrist
        # ====================================================

        left_shoulder = (
            int(landmarks[11].x * w),
            int(landmarks[11].y * h)
        )

        left_elbow = (
            int(landmarks[13].x * w),
            int(landmarks[13].y * h)
        )

        left_wrist = (
            int(landmarks[15].x * w),
            int(landmarks[15].y * h)
        )


        # ====================================================
        # RIGHT ARM
        #
        # 12 = shoulder
        # 14 = elbow
        # 16 = wrist
        # ====================================================

        right_shoulder = (
            int(landmarks[12].x * w),
            int(landmarks[12].y * h)
        )

        right_elbow = (
            int(landmarks[14].x * w),
            int(landmarks[14].y * h)
        )

        right_wrist = (
            int(landmarks[16].x * w),
            int(landmarks[16].y * h)
        )


        # ====================================================
        # DRAW LEFT ARM - BLUE
        # ====================================================

        cv2.line(
            frame,
            left_shoulder,
            left_elbow,
            (255, 0, 0),
            6
        )

        cv2.line(
            frame,
            left_elbow,
            left_wrist,
            (255, 0, 0),
            6
        )


        # ====================================================
        # DRAW RIGHT ARM - RED
        # ====================================================

        cv2.line(
            frame,
            right_shoulder,
            right_elbow,
            (0, 0, 255),
            6
        )

        cv2.line(
            frame,
            right_elbow,
            right_wrist,
            (0, 0, 255),
            6
        )


        # ====================================================
        # CALCULATE LEFT ELBOW ANGLE
        # ====================================================

        left_angle = calculate_angle(
            left_shoulder,
            left_elbow,
            left_wrist
        )


        # ====================================================
        # CALCULATE RIGHT ELBOW ANGLE
        # ====================================================

        right_angle = calculate_angle(
            right_shoulder,
            right_elbow,
            right_wrist
        )


        # ====================================================
        # RAW AVERAGE
        # ====================================================

        raw_average = (
            left_angle +
            right_angle
        ) / 2.0


        # ====================================================
        # ARM DIFFERENCE
        # ====================================================

        arm_difference = abs(
            left_angle -
            right_angle
        )


        # ====================================================
        # SMOOTH ANGLE
        # ====================================================

        angle_history.append(
            raw_average
        )


        average_angle = sum(
            angle_history
        ) / len(angle_history)


        # ====================================================
        # SYNCHRONIZED ARMS
        # ====================================================

        arms_synchronized = (
            arm_difference <=
            MAX_ARM_DIFFERENCE
        )


        # ====================================================
        # FLEXED CONDITION
        # ====================================================

        is_flexed = (

            average_angle <=
            FLEX_THRESHOLD

            and

            arms_synchronized
        )


        # ====================================================
        # EXTENDED CONDITION
        # ====================================================

        is_extended = (

            average_angle >=
            EXTEND_THRESHOLD

            and

            arms_synchronized
        )


        # ====================================================
        # INITIAL STATE
        # ====================================================

        if not initialized:

            if is_extended:

                stage = "EXTENDED"

                initialized = True

                print(
                    "Starting position detected: EXTENDED"
                )


            elif is_flexed:

                stage = "FLEXED"

                initialized = True

                print(
                    "Starting position detected: FLEXED"
                )


        # ====================================================
        # EXTENDED -> FLEXED
        # ====================================================

        if initialized and stage == "EXTENDED":

            extend_counter = 0


            if is_flexed:

                flex_counter += 1

            else:

                flex_counter = 0


            if flex_counter >= CONFIRM_FRAMES:

                stage = "FLEXED"

                flex_counter = 0

                print(
                    "FLEXED detected"
                )


        # ====================================================
        # FLEXED -> EXTENDED
        #
        # THIS COUNTS THE REP
        # ====================================================

        elif initialized and stage == "FLEXED":

            flex_counter = 0


            if is_extended:

                extend_counter += 1

            else:

                extend_counter = 0


            if extend_counter >= CONFIRM_FRAMES:

                rep_count += 1

                stage = "EXTENDED"

                extend_counter = 0


                print()
                print(
                    "=========================================="
                )

                print(
                    f"TRICEP REP = {rep_count}"
                )

                print(
                    f"Left Angle  : {left_angle:.1f}"
                )

                print(
                    f"Right Angle : {right_angle:.1f}"
                )

                print(
                    f"Average     : {average_angle:.1f}"
                )

                print(
                    "=========================================="
                )

                print()


    # ========================================================
    # DISPLAY PANEL
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (720, 350),
        (0, 0, 0),
        -1
    )


    # ========================================================
    # REP
    # ========================================================

    cv2.putText(
        frame,
        f"Tricep Reps: {rep_count}",
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )


    # ========================================================
    # LEFT ANGLE
    # ========================================================

    cv2.putText(
        frame,
        f"Left Elbow: {left_angle:.1f}",
        (25, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )


    # ========================================================
    # RIGHT ANGLE
    # ========================================================

    cv2.putText(
        frame,
        f"Right Elbow: {right_angle:.1f}",
        (25, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )


    # ========================================================
    # AVERAGE
    # ========================================================

    cv2.putText(
        frame,
        f"Average: {average_angle:.1f}",
        (25, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )


    # ========================================================
    # ARM DIFFERENCE
    # ========================================================

    cv2.putText(
        frame,
        f"Arm Difference: {arm_difference:.1f}",
        (25, 172),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    # ========================================================
    # STAGE
    # ========================================================

    cv2.putText(
        frame,
        f"Stage: {stage}",
        (25, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (0, 255, 255),
        2
    )


    # ========================================================
    # STATUS
    # ========================================================

    if not initialized:

        status = "FINDING START POSITION"

    elif stage == "EXTENDED":

        status = "READY - BEND BOTH ARMS"

    else:

        status = "FLEXED - EXTEND BOTH ARMS"


    cv2.putText(
        frame,
        status,
        (25, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )


    # ========================================================
    # THRESHOLDS
    # ========================================================

    cv2.putText(
        frame,
        f"Flex <= {FLEX_THRESHOLD} | "
        f"Extend >= {EXTEND_THRESHOLD}",
        (25, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )


    # ========================================================
    # LEGEND
    # ========================================================

    cv2.putText(
        frame,
        "BLUE = LEFT | RED = RIGHT",
        (25, 315),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "Burn-Ex - Tricep Counter",
        frame
    )


    # ========================================================
    # QUIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

landmarker.close()


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("TRICEP SESSION FINISHED")
print("=" * 70)

print(
    "Total Tricep Reps:",
    rep_count
)

print("=" * 70)