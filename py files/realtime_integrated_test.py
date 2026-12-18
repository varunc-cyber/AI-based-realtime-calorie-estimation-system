import cv2
import mediapipe as mp
import math
import time
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# BURN-EX - INTEGRATED REP COUNTER TEST
# ============================================================
# This version integrates the 5 working counters:
# 1 = Squat
# 2 = Bicep Curl
# 3 = Shoulder Raise
# 4 = ABS Side Bend
# 5 = Tricep
#
# IMPORTANT:
# Exercise selection is MANUAL for this test.
# We will connect Model 2 exercise classification later.
#
# Keyboard:
#   1 = Squat
#   2 = Bicep
#   3 = Shoulder
#   4 = ABS
#   5 = Tricep
#   R = Reset current exercise
#   Q = Quit
# ============================================================


POSE_MODEL = "models/pose_landmarker_full.task"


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
# COMMON ANGLE FUNCTION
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
            0 <= x1 < w and 0 <= y1 < h and
            0 <= x2 < w and 0 <= y2 < h
        ):
            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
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

    def __init__(self, exercise):
        self.exercise = exercise
        self.reset()

    def reset(self):
        self.rep_count = 0
        self.stage = "WAIT"

        # Squat
        self.squat_smoothed = None
        self.squat_down_counter = 0
        self.squat_up_counter = 0
        self.squat_last_rep_time = 0

        # Bicep
        self.bicep_stage = "down"

        # Shoulder
        self.shoulder_stage = "DOWN"
        self.shoulder_last_rep_time = 0

        # ABS
        self.abs_stage = "CENTER"
        self.abs_bend_counter = 0
        self.abs_center_counter = 0
        self.abs_history.clear()

        # Tricep
        self.tricep_initialized = False
        self.tricep_stage = "WAIT"
        self.tricep_flex_counter = 0
        self.tricep_extend_counter = 0
        self.tricep_history.clear()

    abs_history = deque(maxlen=2)
    tricep_history = deque(maxlen=3)


# ============================================================
# RESET STATE
# ============================================================

def new_state(name):
    state = CounterState(name)
    state.abs_history = deque(maxlen=2)
    state.tricep_history = deque(maxlen=3)
    return state


# ============================================================
# EXERCISE NAMES
# ============================================================

EXERCISES = {
    1: "SQUAT",
    2: "BICEP",
    3: "SHOULDER",
    4: "ABS",
    5: "TRICEP"
}


# ============================================================
# MAIN
# ============================================================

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

landmarker = vision.PoseLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    landmarker.close()
    raise SystemExit

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


selected = "SQUAT"
state = new_state(selected)
timestamp_ms = 0


# ============================================================
# THRESHOLDS FROM THE WORKING FILES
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
# ABS TORSO ANGLE
# ============================================================

def calculate_torso_angle(left_shoulder, right_shoulder,
                          left_hip, right_hip):

    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2.0
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2.0

    hip_x = (left_hip.x + right_hip.x) / 2.0
    hip_y = (left_hip.y + right_hip.y) / 2.0

    dx = shoulder_x - hip_x
    dy = shoulder_y - hip_y

    return math.degrees(math.atan2(dx, -dy))


# ============================================================
# MAIN LOOP
# ============================================================

print("=" * 70)
print("BURN-EX - INTEGRATED COUNTER TEST")
print("=" * 70)
print()
print("1 = Squat")
print("2 = Bicep")
print("3 = Shoulder")
print("4 = ABS")
print("5 = Tricep")
print()
print("R = Reset")
print("Q = Quit")
print()
print("Exercise classification is intentionally disabled for this test.")
print("=" * 70)


while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read camera.")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms += 33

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

    if len(result.pose_landmarks) > 0:

        landmarks = result.pose_landmarks[0]

        draw_skeleton(frame, landmarks)

        h, w, _ = frame.shape


        # ====================================================
        # SQUAT
        # ====================================================

        if selected == "SQUAT":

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

            if state.squat_smoothed is None:
                state.squat_smoothed = raw_angle
            else:
                state.squat_smoothed = (
                    SQUAT_ALPHA * raw_angle
                    +
                    (1 - SQUAT_ALPHA) * state.squat_smoothed
                )

            angle = state.squat_smoothed
            state.stage = "UP" if state.stage == "WAIT" else state.stage

            if state.stage == "UP":

                state.squat_up_counter = 0

                if angle < SQUAT_DOWN_ANGLE:
                    state.squat_down_counter += 1
                else:
                    state.squat_down_counter = 0

                if state.squat_down_counter >= SQUAT_CONFIRM_FRAMES:
                    state.stage = "DOWN"
                    state.squat_down_counter = 0

            elif state.stage == "DOWN":

                state.squat_down_counter = 0

                if angle > SQUAT_UP_ANGLE:
                    state.squat_up_counter += 1
                else:
                    state.squat_up_counter = 0

                if state.squat_up_counter >= SQUAT_CONFIRM_FRAMES:

                    if time.time() - state.squat_last_rep_time >= SQUAT_COOLDOWN:
                        state.rep_count += 1
                        state.squat_last_rep_time = time.time()

                    state.stage = "UP"
                    state.squat_up_counter = 0

            info1 = f"Knee Angle: {angle:.1f}"


        # ====================================================
        # BICEP
        # ====================================================

        elif selected == "BICEP":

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
                state.bicep_stage = "down"

            if (
                angle < BICEP_UP_ANGLE
                and
                state.bicep_stage == "down"
            ):
                state.bicep_stage = "up"
                state.rep_count += 1

            state.stage = state.bicep_stage.upper()

            info1 = f"Elbow Angle: {angle:.1f}"

            cv2.line(
                frame, shoulder_point, elbow_point,
                (0, 255, 255), 5
            )
            cv2.line(
                frame, elbow_point, wrist_point,
                (0, 255, 255), 5
            )


        # ====================================================
        # SHOULDER
        # ====================================================

        elif selected == "SHOULDER":

            ls = landmarks[11]
            le = landmarks[13]
            lw = landmarks[15]

            rs = landmarks[12]
            re = landmarks[14]
            rw = landmarks[16]

            left_shoulder = (
                int(ls.x * w), int(ls.y * h)
            )
            left_elbow = (
                int(le.x * w), int(le.y * h)
            )
            left_wrist = (
                int(lw.x * w), int(lw.y * h)
            )

            right_shoulder = (
                int(rs.x * w), int(rs.y * h)
            )
            right_elbow = (
                int(re.x * w), int(re.y * h)
            )
            right_wrist = (
                int(rw.x * w), int(rw.y * h)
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

            raw_average = (
                left_angle + right_angle
            ) / 2.0

            if state.shoulder_stage == "DOWN":

                if raw_average >= SHOULDER_UP_ANGLE:
                    state.shoulder_stage = "UP"

            elif state.shoulder_stage == "UP":

                if raw_average <= SHOULDER_DOWN_ANGLE:

                    if time.time() - state.shoulder_last_rep_time >= SHOULDER_COOLDOWN:
                        state.rep_count += 1
                        state.shoulder_last_rep_time = time.time()

                    state.shoulder_stage = "DOWN"

            state.stage = state.shoulder_stage

            info1 = f"Arm Angle: {raw_average:.1f}"


        # ====================================================
        # ABS SIDE BEND
        # ====================================================

        elif selected == "ABS":

            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_hip = landmarks[23]
            right_hip = landmarks[24]

            raw_angle = calculate_torso_angle(
                left_shoulder,
                right_shoulder,
                left_hip,
                right_hip
            )

            state.abs_history.append(raw_angle)

            smooth_angle = (
                sum(state.abs_history)
                / len(state.abs_history)
            )

            if state.abs_stage == "CENTER":

                if abs(smooth_angle) >= ABS_BEND_ANGLE:
                    state.abs_bend_counter += 1
                else:
                    state.abs_bend_counter = 0

                if state.abs_bend_counter >= ABS_CONFIRM_FRAMES:
                    state.abs_stage = "BENDING"
                    state.abs_bend_counter = 0

            elif state.abs_stage == "BENDING":

                if abs(smooth_angle) <= ABS_CENTER_ANGLE:
                    state.abs_center_counter += 1
                else:
                    state.abs_center_counter = 0

                if state.abs_center_counter >= ABS_CONFIRM_FRAMES:
                    state.rep_count += 1
                    state.abs_stage = "CENTER"
                    state.abs_center_counter = 0

            state.stage = state.abs_stage

            info1 = f"Torso Angle: {smooth_angle:.1f}"


        # ====================================================
        # TRICEP
        # ====================================================

        elif selected == "TRICEP":

            ls = landmarks[11]
            le = landmarks[13]
            lw = landmarks[15]

            rs = landmarks[12]
            re = landmarks[14]
            rw = landmarks[16]

            left_shoulder = (
                int(ls.x * w), int(ls.y * h)
            )
            left_elbow = (
                int(le.x * w), int(le.y * h)
            )
            left_wrist = (
                int(lw.x * w), int(lw.y * h)
            )

            right_shoulder = (
                int(rs.x * w), int(rs.y * h)
            )
            right_elbow = (
                int(re.x * w), int(re.y * h)
            )
            right_wrist = (
                int(rw.x * w), int(rw.y * h)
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

            raw_average = (
                left_angle + right_angle
            ) / 2.0

            arm_difference = abs(
                left_angle - right_angle
            )

            state.tricep_history.append(raw_average)

            average_angle = (
                sum(state.tricep_history)
                / len(state.tricep_history)
            )

            arms_synchronized = (
                arm_difference <= TRICEP_MAX_ARM_DIFFERENCE
            )

            is_flexed = (
                average_angle <= TRICEP_FLEX_THRESHOLD
                and arms_synchronized
            )

            is_extended = (
                average_angle >= TRICEP_EXTEND_THRESHOLD
                and arms_synchronized
            )

            if not state.tricep_initialized:

                if is_extended:
                    state.tricep_stage = "EXTENDED"
                    state.tricep_initialized = True

                elif is_flexed:
                    state.tricep_stage = "FLEXED"
                    state.tricep_initialized = True

            if state.tricep_initialized:

                if state.tricep_stage == "EXTENDED":

                    if is_flexed:
                        state.tricep_flex_counter += 1
                    else:
                        state.tricep_flex_counter = 0

                    if state.tricep_flex_counter >= TRICEP_CONFIRM_FRAMES:
                        state.tricep_stage = "FLEXED"
                        state.tricep_flex_counter = 0

                elif state.tricep_stage == "FLEXED":

                    if is_extended:
                        state.tricep_extend_counter += 1
                    else:
                        state.tricep_extend_counter = 0

                    if state.tricep_extend_counter >= TRICEP_CONFIRM_FRAMES:
                        state.rep_count += 1
                        state.tricep_stage = "EXTENDED"
                        state.tricep_extend_counter = 0

            state.stage = state.tricep_stage

            info1 = f"Elbow Avg: {average_angle:.1f}"


    else:
        info1 = "No pose detected"


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (590, 145),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Exercise: {selected}",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Reps: {state.rep_count}",
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Stage: {state.stage}",
        (25, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        info1,
        (270, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "1 Squat | 2 Bicep | 3 Shoulder | 4 ABS | 5 Tricep | R Reset | Q Quit",
        (18, 470),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1
    )


    cv2.imshow(
        "Burn-Ex - Integrated Counter Test",
        frame
    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("1"):
        selected = "SQUAT"
        state = new_state(selected)

    elif key == ord("2"):
        selected = "BICEP"
        state = new_state(selected)

    elif key == ord("3"):
        selected = "SHOULDER"
        state = new_state(selected)

    elif key == ord("4"):
        selected = "ABS"
        state = new_state(selected)

    elif key == ord("5"):
        selected = "TRICEP"
        state = new_state(selected)

    elif key == ord("r"):
        state = new_state(selected)


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print()
print("=" * 70)
print("BURN-EX TEST FINISHED")
print("=" * 70)
print(f"Last selected exercise : {selected}")
print(f"Last rep count         : {state.rep_count}")
print("=" * 70)