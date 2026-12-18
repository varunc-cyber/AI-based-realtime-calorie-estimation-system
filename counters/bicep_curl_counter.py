import cv2
import mediapipe as mp
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# SETTINGS
# ============================================================

POSE_MODEL = "pose_landmarker_full.task"

# Angle thresholds for bicep curl
# Arm extended  -> large angle
# Arm contracted -> small angle

DOWN_ANGLE = 150
UP_ANGLE = 60


# ============================================================
# CALCULATE ANGLE
# ============================================================

def calculate_angle(a, b, c):
    """
    Calculate angle ABC.

    a = first point
    b = middle point (joint)
    c = third point
    """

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
print("BICEP CURL REP COUNTER")
print("=" * 60)
print()
print("Keep your upper arm reasonably stable.")
print("Perform curls slowly and clearly.")
print("Press Q to quit.")
print()


# ============================================================
# REP VARIABLES
# ============================================================

rep_count = 0

stage = "down"

last_angle = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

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

    result = landmarker.detect(
        mp_image
    )


    # ========================================================
    # IF POSE DETECTED
    # ========================================================

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]


        h, w, _ = frame.shape


        # ====================================================
        # USE RIGHT ARM
        #
        # 12 = right shoulder
        # 14 = right elbow
        # 16 = right wrist
        # ====================================================

        shoulder = landmarks[12]

        elbow = landmarks[14]

        wrist = landmarks[16]


        # ====================================================
        # PIXEL COORDINATES
        # ====================================================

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


        # ====================================================
        # CALCULATE ELBOW ANGLE
        # ====================================================

        angle = calculate_angle(
            shoulder_point,
            elbow_point,
            wrist_point
        )


        last_angle = angle


        # ====================================================
        # REPETITION LOGIC
        # ====================================================

        # Arm is extended
        if angle > DOWN_ANGLE:

            stage = "down"


        # Arm is contracted
        if (
            angle < UP_ANGLE
            and
            stage == "down"
        ):

            stage = "up"

            rep_count += 1


        # ====================================================
        # DRAW ARM SKELETON
        # ====================================================

        cv2.line(
            frame,
            shoulder_point,
            elbow_point,
            (0, 255, 0),
            3
        )

        cv2.line(
            frame,
            elbow_point,
            wrist_point,
            (0, 255, 0),
            3
        )


        # ====================================================
        # DRAW JOINTS
        # ====================================================

        cv2.circle(
            frame,
            shoulder_point,
            7,
            (0, 255, 0),
            -1
        )

        cv2.circle(
            frame,
            elbow_point,
            7,
            (0, 255, 0),
            -1
        )

        cv2.circle(
            frame,
            wrist_point,
            7,
            (0, 255, 0),
            -1
        )


    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (430, 130),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        f"Reps: {rep_count}",
        (25, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        3
    )


    cv2.putText(
        frame,
        f"Angle: {last_angle:.1f}",
        (25, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Stage: {stage.upper()}",
        (25, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Burn-Ex - Bicep Curl Rep Counter",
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
print("Total Bicep Curl Reps:", rep_count)