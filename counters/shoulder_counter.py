import cv2
import mediapipe as mp
import math
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# SETTINGS
# ============================================================

POSE_MODEL = "pose_landmarker_full.task"

# ------------------------------------------------------------
# YOUR ACTUAL MEASUREMENTS
#
# Arms DOWN:
#   Left  ≈ 47-52°
#   Right ≈ 47-52°
#
# Arms UP:
#   Left  ≈ 110-117°
#   Right ≈ 110-117°
#
# We use a safe gap.
# ------------------------------------------------------------

UP_ANGLE = 100
DOWN_ANGLE = 70

# Prevent accidental double counting
REP_COOLDOWN = 0.4

# Smoothing is ONLY for display
# Rep detection uses RAW angle
ALPHA = 0.60


# ============================================================
# FULL BODY SKELETON CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [

    # -------------------------
    # Face
    # -------------------------

    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),

    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),

    # -------------------------
    # Shoulders
    # -------------------------

    (11, 12),

    # -------------------------
    # Left arm
    # -------------------------

    (11, 13),
    (13, 15),

    # -------------------------
    # Right arm
    # -------------------------

    (12, 14),
    (14, 16),

    # -------------------------
    # Torso
    # -------------------------

    (11, 23),
    (12, 24),
    (23, 24),

    # -------------------------
    # Left leg
    # -------------------------

    (23, 25),
    (25, 27),

    # -------------------------
    # Right leg
    # -------------------------

    (24, 26),
    (26, 28),

    # -------------------------
    # Feet
    # -------------------------

    (27, 29),
    (27, 31),

    (28, 30),
    (28, 32)
]


# ============================================================
# CALCULATE ANGLE
# ============================================================

def calculate_angle(a, b, c):

    """
    Calculate angle ABC.

    a = first point
    b = middle point / joint
    c = third point
    """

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
# LOAD MEDIAPIPE
# ============================================================

print("=" * 60)
print("BURN-EX - SHOULDER REP COUNTER")
print("=" * 60)

print()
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


print("MediaPipe loaded successfully.")


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    landmarker.close()

    raise SystemExit


print()
print("Webcam started.")
print()
print("Exercise: SHOULDER RAISE")
print()
print("DOWN  : approximately 50°")
print("UP    : approximately 110°")
print()
print("Move both arms up and down.")
print("Fast movement is supported.")
print("Press Q to quit.")
print()


# ============================================================
# REP VARIABLES
# ============================================================

rep_count = 0

# Initial position
stage = "DOWN"


# ------------------------------------------------------------
# Time of previous repetition
# ------------------------------------------------------------

last_rep_time = 0


# ------------------------------------------------------------
# Raw angles
# ------------------------------------------------------------

left_raw_angle = 0.0
right_raw_angle = 0.0
raw_average_angle = 0.0


# ------------------------------------------------------------
# Smoothed angles
# ------------------------------------------------------------

left_angle = 0.0
right_angle = 0.0
average_angle = 0.0


left_smooth = None
right_smooth = None


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # ========================================================
    # READ CAMERA
    # ========================================================

    ret, frame = cap.read()


    if not ret:

        print("Could not read camera.")

        break


    # ========================================================
    # MIRROR CAMERA
    # ========================================================

    frame = cv2.flip(
        frame,
        1
    )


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

        print(
            "MediaPipe error:",
            e
        )

        continue


    # ========================================================
    # IF PERSON DETECTED
    # ========================================================

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]

        h, w, _ = frame.shape


        # ====================================================
        # DRAW FULL BODY SKELETON
        # ====================================================

        for start_idx, end_idx in POSE_CONNECTIONS:

            start = landmarks[start_idx]

            end = landmarks[end_idx]


            x1 = int(
                start.x * w
            )

            y1 = int(
                start.y * h
            )


            x2 = int(
                end.x * w
            )

            y2 = int(
                end.y * h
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
                    3
                )


        # ====================================================
        # DRAW ALL LANDMARK DOTS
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

        left_shoulder_lm = landmarks[11]

        left_elbow_lm = landmarks[13]

        left_wrist_lm = landmarks[15]


        left_shoulder = (
            int(left_shoulder_lm.x * w),
            int(left_shoulder_lm.y * h)
        )


        left_elbow = (
            int(left_elbow_lm.x * w),
            int(left_elbow_lm.y * h)
        )


        left_wrist = (
            int(left_wrist_lm.x * w),
            int(left_wrist_lm.y * h)
        )


        # ====================================================
        # RIGHT ARM
        #
        # 12 = shoulder
        # 14 = elbow
        # 16 = wrist
        # ====================================================

        right_shoulder_lm = landmarks[12]

        right_elbow_lm = landmarks[14]

        right_wrist_lm = landmarks[16]


        right_shoulder = (
            int(right_shoulder_lm.x * w),
            int(right_shoulder_lm.y * h)
        )


        right_elbow = (
            int(right_elbow_lm.x * w),
            int(right_elbow_lm.y * h)
        )


        right_wrist = (
            int(right_wrist_lm.x * w),
            int(right_wrist_lm.y * h)
        )


        # ====================================================
        # HIGHLIGHT LEFT ARM
        # BLUE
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
        # HIGHLIGHT RIGHT ARM
        # RED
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
        # HIGHLIGHT ARM JOINTS
        # ====================================================

        arm_points = [

            left_shoulder,
            left_elbow,
            left_wrist,

            right_shoulder,
            right_elbow,
            right_wrist
        ]


        for point in arm_points:

            cv2.circle(
                frame,
                point,
                8,
                (0, 255, 255),
                -1
            )


        # ====================================================
        # CALCULATE LEFT ELBOW ANGLE
        # ====================================================

        left_raw_angle = calculate_angle(
            left_shoulder,
            left_elbow,
            left_wrist
        )


        # ====================================================
        # CALCULATE RIGHT ELBOW ANGLE
        # ====================================================

        right_raw_angle = calculate_angle(
            right_shoulder,
            right_elbow,
            right_wrist
        )


        # ====================================================
        # RAW AVERAGE
        #
        # IMPORTANT:
        # REP DETECTION USES THIS RAW VALUE.
        #
        # This makes fast movements responsive.
        # ====================================================

        raw_average_angle = (
            left_raw_angle +
            right_raw_angle
        ) / 2.0


        # ====================================================
        # SMOOTHING FOR DISPLAY ONLY
        # ====================================================

        if left_smooth is None:

            left_smooth = left_raw_angle

        else:

            left_smooth = (
                ALPHA * left_raw_angle
                +
                (1 - ALPHA) * left_smooth
            )


        if right_smooth is None:

            right_smooth = right_raw_angle

        else:

            right_smooth = (
                ALPHA * right_raw_angle
                +
                (1 - ALPHA) * right_smooth
            )


        left_angle = left_smooth

        right_angle = right_smooth


        average_angle = (
            left_angle +
            right_angle
        ) / 2.0


        # ====================================================
        # FAST REP DETECTION
        # ====================================================
        #
        # DOWN -> UP
        #
        # If average raw angle crosses 100°
        # ====================================================

        current_time = time.time()


        if stage == "DOWN":

            if raw_average_angle >= UP_ANGLE:

                stage = "UP"

                print(
                    f"UP detected | "
                    f"Angle: {raw_average_angle:.1f}"
                )


        # ====================================================
        # UP -> DOWN
        #
        # If average raw angle crosses 70°
        #
        # Then count 1 rep.
        # ====================================================

        elif stage == "UP":

            if raw_average_angle <= DOWN_ANGLE:

                if (
                    current_time -
                    last_rep_time
                    >= REP_COOLDOWN
                ):

                    rep_count += 1

                    last_rep_time = current_time

                    print(
                        f"SHOULDER REP: "
                        f"{rep_count}"
                    )


                stage = "DOWN"


    # ========================================================
    # DISPLAY PANEL
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (650, 255),
        (0, 0, 0),
        -1
    )


    # ========================================================
    # REP COUNT
    # ========================================================

    cv2.putText(
        frame,
        f"Shoulder Reps: {rep_count}",
        (25, 45),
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
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # RIGHT ANGLE
    # ========================================================

    cv2.putText(
        frame,
        f"Right Elbow: {right_angle:.1f}",
        (25, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # DISPLAY AVERAGE
    # ========================================================

    cv2.putText(
        frame,
        f"Average: {average_angle:.1f}",
        (25, 138),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # DISPLAY RAW ANGLE
    # ========================================================

    cv2.putText(
        frame,
        f"Raw: {raw_average_angle:.1f}",
        (25, 168),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # STAGE
    # ========================================================

    cv2.putText(
        frame,
        f"Stage: {stage}",
        (25, 198),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )


    # ========================================================
    # THRESHOLDS
    # ========================================================

    cv2.putText(
        frame,
        f"UP >= {UP_ANGLE}   DOWN <= {DOWN_ANGLE}",
        (25, 228),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


    # ========================================================
    # LEGEND
    # ========================================================

    cv2.putText(
        frame,
        "BLUE = LEFT | RED = RIGHT",
        (25, 248),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Burn-Ex - Shoulder Counter",
        frame
    )


    # ========================================================
    # Q TO QUIT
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
# FINAL RESULT
# ============================================================

print()
print("=" * 60)
print("SESSION FINISHED")
print("=" * 60)

print(
    "Total Shoulder Reps:",
    rep_count
)