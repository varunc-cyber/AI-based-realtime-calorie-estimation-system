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

# Based on your actual camera:
# Standing ≈ 178°
# Deep squat ≈ 115°
DOWN_ANGLE = 135
UP_ANGLE = 160

# Number of consecutive frames required
CONFIRM_FRAMES = 2

# Prevent double counting
REP_COOLDOWN = 0.5


# ============================================================
# FULL BODY SKELETON CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [

    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),

    # Shoulders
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

    # Torso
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
# CALCULATE ANGLE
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
# MEDIAPIPE
# ============================================================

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


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    landmarker.close()

    raise SystemExit


print("=" * 60)
print("BURN-EX - FAST SQUAT REP COUNTER")
print("=" * 60)

print()
print("Stand straight first.")
print("Then perform a complete squat.")
print("You do NOT need to hold the squat.")
print("Press Q to quit.")
print()


# ============================================================
# REP VARIABLES
# ============================================================

rep_count = 0

# Start in UP position
stage = "UP"

last_angle = 180.0

# Confirmation counters
down_counter = 0
up_counter = 0

# Last rep time
last_rep_time = 0


# ============================================================
# ANGLE SMOOTHING
# ============================================================

smoothed_angle = None

# Smoothing factor
ALPHA = 0.35


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Could not read camera.")

        break


    # ========================================================
    # MIRROR CAMERA
    # ========================================================

    frame = cv2.flip(frame, 1)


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

        continue


    # ========================================================
    # DEFAULT STATUS
    # ========================================================

    down_status = f"DOWN: {down_counter}/{CONFIRM_FRAMES}"
    up_status = f"UP: {up_counter}/{CONFIRM_FRAMES}"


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
                and 0 <= y1 < h
                and 0 <= x2 < w
                and 0 <= y2 < h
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
                and 0 <= y < h
            ):

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )


        # ====================================================
        # LEFT LEG
        # ====================================================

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


        # ====================================================
        # KNEE ANGLE
        # ====================================================

        raw_angle = calculate_angle(
            hip_point,
            knee_point,
            ankle_point
        )


        # ====================================================
        # SMOOTH ANGLE
        # ====================================================

        if smoothed_angle is None:

            smoothed_angle = raw_angle

        else:

            smoothed_angle = (
                ALPHA * raw_angle
                +
                (1 - ALPHA) * smoothed_angle
            )


        last_angle = smoothed_angle


        # ====================================================
        # REP STATE MACHINE
        # ====================================================

        current_time = time.time()


        # ----------------------------------------------------
        # STATE 1: UP
        # ----------------------------------------------------

        if stage == "UP":

            up_counter = 0

            if last_angle < DOWN_ANGLE:

                down_counter += 1

            else:

                down_counter = 0


            # ----------------------------------------------
            # Confirm DOWN
            # ----------------------------------------------

            if down_counter >= CONFIRM_FRAMES:

                stage = "DOWN"

                down_counter = 0

                up_counter = 0


        # ----------------------------------------------------
        # STATE 2: DOWN
        # ----------------------------------------------------

        elif stage == "DOWN":

            down_counter = 0

            if last_angle > UP_ANGLE:

                up_counter += 1

            else:

                up_counter = 0


            # ----------------------------------------------
            # Confirm UP
            # ----------------------------------------------

            if up_counter >= CONFIRM_FRAMES:

                # ------------------------------------------
                # Cooldown
                # ------------------------------------------

                if (
                    current_time - last_rep_time
                    >= REP_COOLDOWN
                ):

                    rep_count += 1

                    last_rep_time = current_time

                stage = "UP"

                up_counter = 0

                down_counter = 0


        down_status = (
            f"DOWN: "
            f"{down_counter}/{CONFIRM_FRAMES}"
        )

        up_status = (
            f"UP: "
            f"{up_counter}/{CONFIRM_FRAMES}"
        )


    # ========================================================
    # DISPLAY PANEL
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (590, 165),
        (0, 0, 0),
        -1
    )


    # ========================================================
    # REP COUNT
    # ========================================================

    cv2.putText(
        frame,
        f"Squat Reps: {rep_count}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )


    # ========================================================
    # ANGLE
    # ========================================================

    cv2.putText(
        frame,
        f"Knee Angle: {last_angle:.1f}",
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # ========================================================
    # STAGE
    # ========================================================

    cv2.putText(
        frame,
        f"Stage: {stage}",
        (25, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )


    # ========================================================
    # CONFIRMATION
    # ========================================================

    cv2.putText(
        frame,
        down_status,
        (25, 137),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        up_status,
        (220, 137),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Burn-Ex - Squat Rep Counter",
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


print()
print("=" * 60)
print("SESSION FINISHED")
print("=" * 60)

print(
    "Total Squat Reps:",
    rep_count
)