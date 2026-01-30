import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ────────────────────────────────────────────────
# HandLandmarker setup (modern API)
# ────────────────────────────────────────────────
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

# Model file - auto-downloads on first run if not present
# Official URL: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
model_path = "hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)

# ────────────────────────────────────────────────
# Webcam & Canvas
# ────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

canvas = np.ones((720, 1280, 3), dtype=np.uint8) * 255  # white canvas
current_color = (0, 0, 255)  # red in BGR

prev_x, prev_y = 0, 0

colors = {
    'red': (0, 0, 255),
    'green': (0, 255, 0),
    'blue': (255, 0, 0),
    'yellow': (0, 255, 255),
    'eraser': (255, 255, 255)
}

color_buttons = [
    (100, 'red'), (250, 'green'), (400, 'blue'),
    (550, 'yellow'), (700, 'eraser')
]

frame_timestamp = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror for natural feel
    h, w, _ = frame.shape

    # Prepare MediaPipe image (RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Increment timestamp (ms) - approximate for VIDEO mode
    frame_timestamp += 33  # ~30 fps

    # Detect hands
    detection_result = landmarker.detect_for_video(mp_image, frame_timestamp)

    if detection_result.hand_landmarks:
        hand_landmarks_list = detection_result.hand_landmarks[0]  # first hand

        # Landmark 8 = index tip, 12 = middle tip
        index_tip = hand_landmarks_list[8]
        ix = int(index_tip.x * w)
        iy = int(index_tip.y * h)

        middle_tip = hand_landmarks_list[12]
        my = int(middle_tip.y * h)

        # Check if fingers "up" (tip y < PIP joint y, with tolerance)
        index_pip_y = int(hand_landmarks_list[6].y * h)
        middle_pip_y = int(hand_landmarks_list[10].y * h)

        index_up = iy < index_pip_y - 20
        middle_up = my < middle_pip_y - 20

        if index_up and not middle_up:
            # Drawing mode
            if prev_x != 0 and prev_y != 0:
                cv2.line(canvas, (prev_x, prev_y), (ix, iy), current_color, thickness=12, lineType=cv2.LINE_AA)
            prev_x, prev_y = ix, iy
        elif index_up and middle_up:
            # Selection mode (point at top buttons)
            prev_x, prev_y = 0, 0
            if iy < 120:
                for btn_x, col_name in color_buttons:
                    if abs(ix - btn_x) < 60:
                        current_color = colors[col_name]
                        break
        else:
            prev_x, prev_y = 0, 0

        # Optional: visualize some landmarks
        for lm in hand_landmarks_list:
            lx = int(lm.x * w)
            ly = int(lm.y * h)
            cv2.circle(frame, (lx, ly), 5, (255, 0, 255), -1)

    # Blend canvas over camera feed
    blended = cv2.addWeighted(frame, 0.65, canvas, 0.35, 0)

    # Draw color buttons at top
    for btn_x, col_name in color_buttons:
        c = colors[col_name]
        cv2.rectangle(blended, (btn_x - 40, 20), (btn_x + 40, 100), c, -1)
        cv2.rectangle(blended, (btn_x - 40, 20), (btn_x + 40, 100), (80, 80, 80), 2)
        text_color = (255, 255, 255) if col_name != 'eraser' else (30, 30, 30)
        cv2.putText(blended, col_name[0].upper(), (btn_x - 12, 70),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, text_color, 2)

    cv2.imshow("Air Canvas - Live Feed", blended)
    cv2.imshow("Pure Canvas", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c'):
        canvas[:] = 255  # clear

# Cleanup
cap.release()
cv2.destroyAllWindows()
landmarker.close()