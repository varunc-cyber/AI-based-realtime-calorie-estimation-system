import cv2
import mediapipe as mp
import math
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# BURN-EX - ABS / STANDING SIDE BEND REP COUNTER
# ============================================================

POSE_MODEL = "pose_landmarker_full.task"


# ============================================================
# SETTINGS
# ============================================================

# Angle at which we consider the body bent

BEND_ANGLE = 15


# Angle at which body is considered back to center

CENTER_ANGLE = 8


# Number of frames used for angle smoothing

SMOOTHING_FRAMES = 2


# Number of frames that must satisfy the condition

CONFIRM_FRAMES = 2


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
# MEDIAPIPE
# ============================================================

print("=" * 65)
print("BURN-EX - ABS SIDE BEND REP COUNTER")
print("=" * 65)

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


print("MediaPipe loaded.")
print()


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    landmarker.close()

    raise SystemExit


cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)


# ============================================================
# REP VARIABLES
# ============================================================

rep_count = 0


# Possible stages:
#
# CENTER
# BENDING
# WAIT_CENTER

stage = "CENTER"


last_angle = 0.0

last_side = "CENTER"


# ============================================================
# CONFIRMATION COUNTERS
# ============================================================

bend_counter = 0

center_counter = 0


# ============================================================
# ANGLE SMOOTHING
# ============================================================

angle_history = deque(
    maxlen=SMOOTHING_FRAMES
)


# ============================================================
# TIMESTAMP
# ============================================================

timestamp_ms = 0


# ============================================================
# FUNCTION
# CALCULATE TORSO ANGLE
# ============================================================

def calculate_torso_angle(

    shoulder_left,
    shoulder_right,
    hip_left,
    hip_right
):

    # --------------------------------------------------------
    # Shoulder midpoint
    # --------------------------------------------------------

    shoulder_x = (

        shoulder_left.x
        +
        shoulder_right.x

    ) / 2.0


    shoulder_y = (

        shoulder_left.y
        +
        shoulder_right.y

    ) / 2.0


    # --------------------------------------------------------
    # Hip midpoint
    # --------------------------------------------------------

    hip_x = (

        hip_left.x
        +
        hip_right.x

    ) / 2.0


    hip_y = (

        hip_left.y
        +
        hip_right.y

    ) / 2.0


    # --------------------------------------------------------
    # Vector:
    #
    # Hip midpoint → Shoulder midpoint
    # --------------------------------------------------------

    dx = shoulder_x - hip_x

    dy = shoulder_y - hip_y


    # --------------------------------------------------------
    # Angle relative to vertical
    #
    # Straight:
    # approximately 0°
    #
    # Bent:
    # larger angle
    # --------------------------------------------------------

    angle = math.degrees(

        math.atan2(

            dx,

            -dy
        )
    )


    return angle


# ============================================================
# FUNCTION
# DRAW SKELETON
# ============================================================

def draw_skeleton(

    frame,
    landmarks
):

    h, w, _ = frame.shape


    # ========================================================
    # DRAW CONNECTIONS
    # ========================================================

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


    # ========================================================
    # DRAW LANDMARKS
    # ========================================================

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


# ============================================================
# MAIN LOOP
# ============================================================

print("Keep your FULL BODY visible.")
print()
print("Stand straight first.")
print()
print("Then perform side bends.")
print()
print("One bend + return to center = 1 REP.")
print()
print("Press Q to quit.")
print()


while True:

    # ========================================================
    # READ CAMERA
    # ========================================================

    ret, frame = cap.read()


    if not ret:

        print("Could not read camera.")

        break


    # ========================================================
    # FLIP CAMERA
    # ========================================================

    frame = cv2.flip(

        frame,

        1
    )


    # ========================================================
    # RESIZE
    # ========================================================

    frame = cv2.resize(

        frame,

        (640, 480)
    )


    # ========================================================
    # BGR → RGB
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
    # TIMESTAMP
    # ========================================================

    timestamp_ms += 33


    # ========================================================
    # POSE DETECTION
    # ========================================================

    try:

        result = landmarker.detect_for_video(

            mp_image,

            timestamp_ms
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


        # ====================================================
        # DRAW SKELETON
        # ====================================================

        draw_skeleton(

            frame,

            landmarks
        )


        # ====================================================
        # GET SHOULDERS
        #
        # 11 = left shoulder
        # 12 = right shoulder
        # ====================================================

        left_shoulder = landmarks[11]

        right_shoulder = landmarks[12]


        # ====================================================
        # GET HIPS
        #
        # 23 = left hip
        # 24 = right hip
        # ====================================================

        left_hip = landmarks[23]

        right_hip = landmarks[24]


        # ====================================================
        # CALCULATE TORSO ANGLE
        # ====================================================

        raw_angle = calculate_torso_angle(

            left_shoulder,

            right_shoulder,

            left_hip,

            right_hip
        )


        # ====================================================
        # SMOOTH ANGLE
        # ====================================================

        angle_history.append(

            raw_angle
        )


        smooth_angle = sum(

            angle_history

        ) / len(angle_history)


        last_angle = smooth_angle


        # ====================================================
        # DETERMINE SIDE
        # ====================================================

        if smooth_angle > BEND_ANGLE:

            current_side = "RIGHT"


        elif smooth_angle < -BEND_ANGLE:

            current_side = "LEFT"


        else:

            current_side = "CENTER"


        last_side = current_side


        # ====================================================
        # STAGE 1
        #
        # CENTER
        #
        # User must start from center.
        # ====================================================

        if stage == "CENTER":


            # ------------------------------------------------
            # User is bending
            # ------------------------------------------------

            if abs(smooth_angle) >= BEND_ANGLE:

                bend_counter += 1

            else:

                bend_counter = 0


            # ------------------------------------------------
            # Confirm bend
            # ------------------------------------------------

            if bend_counter >= CONFIRM_FRAMES:

                stage = "BENDING"

                center_counter = 0

                bend_counter = 0


        # ====================================================
        # STAGE 2
        #
        # BENDING
        #
        # Wait until user returns to center.
        # ====================================================

        elif stage == "BENDING":


            if abs(smooth_angle) <= CENTER_ANGLE:

                center_counter += 1

            else:

                center_counter = 0


            # ------------------------------------------------
            # Confirm return to center
            # ------------------------------------------------

            if center_counter >= CONFIRM_FRAMES:


                # ============================================
                # ONE COMPLETE REP
                # ============================================

                rep_count += 1


                stage = "CENTER"


                center_counter = 0


        # ====================================================
        # DISPLAY TORSO GUIDE
        # ====================================================

        h, w, _ = frame.shape


        shoulder_mid_x = int(

            (

                left_shoulder.x
                +
                right_shoulder.x

            ) / 2 * w
        )


        shoulder_mid_y = int(

            (

                left_shoulder.y
                +
                right_shoulder.y

            ) / 2 * h
        )


        hip_mid_x = int(

            (

                left_hip.x
                +
                right_hip.x

            ) / 2 * w
        )


        hip_mid_y = int(

            (

                left_hip.y
                +
                right_hip.y

            ) / 2 * h
        )


        # ====================================================
        # DRAW TORSO CENTER LINE
        # ====================================================

        cv2.line(

            frame,

            (

                hip_mid_x,

                hip_mid_y
            ),

            (

                shoulder_mid_x,

                shoulder_mid_y
            ),

            (255, 0, 255),

            5
        )


        # ====================================================
        # DRAW CENTER POINTS
        # ====================================================

        cv2.circle(

            frame,

            (

                shoulder_mid_x,

                shoulder_mid_y
            ),

            8,

            (255, 0, 255),

            -1
        )


        cv2.circle(

            frame,

            (

                hip_mid_x,

                hip_mid_y
            ),

            8,

            (255, 0, 255),

            -1
        )


    else:

        # ====================================================
        # NO POSE
        # ====================================================

        last_side = "NO POSE"


    # ========================================================
    # DISPLAY PANEL
    # ========================================================

    cv2.rectangle(

        frame,

        (10, 10),

        (550, 165),

        (0, 0, 0),

        -1
    )


    # ========================================================
    # REPS
    # ========================================================

    cv2.putText(

        frame,

        f"ABS Reps: {rep_count}",

        (25, 48),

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

        f"Torso Angle: {last_angle:.1f}",

        (25, 82),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2
    )


    # ========================================================
    # SIDE
    # ========================================================

    cv2.putText(

        frame,

        f"Bend: {last_side}",

        (25, 112),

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

        (25, 142),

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

        f"Bend >= {BEND_ANGLE} | Center <= {CENTER_ANGLE}",

        (250, 142),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        (255, 255, 255),

        1
    )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(

        "Burn-Ex - ABS Side Bend Counter",

        frame
    )


    # ========================================================
    # Q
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
print("=" * 65)
print("ABS SESSION FINISHED")
print("=" * 65)
print("Total ABS Reps:", rep_count)
print("=" * 65)