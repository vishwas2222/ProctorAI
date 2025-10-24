import warnings
warnings.filterwarnings("ignore")

import cv2
import threading
import time
import numpy as np
import speech_recognition as sr
from ultralytics import YOLO
import mediapipe as mp
import torch
import winsound
from collections import deque

# =====================================
# 🔹 Initialize models
# =====================================
# YOLOv8 model
yolo_model = YOLO('yolov8n.pt')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
yolo_model.model.to(device)

# MediaPipe
mp_face = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=3)
mp_hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# =====================================
# 🔹 Global flags & locks
# =====================================
running = True

voice_active = False
last_voice_time = 0

face_data = {"count": 0, "turned_away": False, "no_face": False, "eye_alert": False,
             "blink": 0, "eye_velocity": 0.0}
hand_alert = False
yolo_results = None
gesture_alert = False

face_lock = threading.Lock()
yolo_lock = threading.Lock()
hand_lock = threading.Lock()
gesture_lock = threading.Lock()

current_alerts = set()
gaze_history = deque(maxlen=5)

EAR_THRESH = 0.21
EAR_CONSEC_FRAMES = 3
blink_counter = 0
total_blinks = 0
SILENCE_TIMEOUT = 4  # seconds

# =====================================
# 🔹 Helper functions
# =====================================
def eye_aspect_ratio(landmarks, left_indices, right_indices):
    def ear(points):
        A = np.linalg.norm(points[1]-points[5])
        B = np.linalg.norm(points[2]-points[4])
        C = np.linalg.norm(points[0]-points[3])
        return (A+B)/(2.0*C)
    left = np.array([[landmarks[i].x, landmarks[i].y] for i in left_indices])
    right = np.array([[landmarks[i].x, landmarks[i].y] for i in right_indices])
    return (ear(left) + ear(right))/2.0

# =====================================
# 🔹 Continuous beep thread
# =====================================
last_alert_state = False
def beep_thread():
    global last_alert_state
    while running:
        alert_state = voice_active or face_data["turned_away"] or face_data["eye_alert"] or face_data["no_face"] or hand_alert or gesture_alert
        with yolo_lock:
            if yolo_results:
                for r in yolo_results.boxes.data.tolist():
                    x1, y1, x2, y2, conf, cls = r
                    cls_name = yolo_model.names[int(cls)]
                    if cls_name in ['cell phone', 'laptop'] and conf > 0.7:
                        alert_state = True
                        break
        if alert_state and not last_alert_state:
            winsound.Beep(900, 300)
        last_alert_state = alert_state
        time.sleep(0.1)

threading.Thread(target=beep_thread, daemon=True).start()

# =====================================
# 🔹 Non-blocking voice detection
# =====================================
def start_voice_listener():
    global voice_active, last_voice_time
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
    
    def callback(recognizer, audio):
        global voice_active, last_voice_time
        try:
            text = recognizer.recognize_google(audio)
            if text.strip():
                voice_active = True
                last_voice_time = time.time()
                print(f"[Voice] Detected: {text}")
        except:
            voice_active = False

    stop_listen = recognizer.listen_in_background(mic, callback)
    return stop_listen

stop_listen = start_voice_listener()

# =====================================
# 🔹 YOLO detection thread
# =====================================
def yolo_thread(frame_getter):
    global yolo_results
    frame_skip = 3
    count = 0
    while running:
        frame = frame_getter()
        if frame is None:
            time.sleep(0.05)
            continue
        count += 1
        if count % frame_skip != 0:
            time.sleep(0.05)
            continue
        small_frame = cv2.resize(frame, (320, 240))
        results = yolo_model(small_frame, verbose=False)
        with yolo_lock:
            yolo_results = results[0]
        time.sleep(0.05)

# =====================================
# 🔹 FaceMesh + Hand + Eye gaze + Blink thread
# =====================================
def facemesh_thread(frame_getter):
    global face_data, hand_alert, gaze_history, blink_counter, total_blinks
    no_face_start = None
    TURN_AWAY_ANGLE = 25
    LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

    while running:
        frame = frame_getter()
        if frame is None:
            time.sleep(0.05)
            continue
        ih, iw = frame.shape[:2]
        frame_rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
        results_face = mp_face.process(frame_rgb)
        results_hands = mp_hands.process(frame_rgb)

        # --- Face detection ---
        with face_lock:
            face_data["eye_velocity"] = 0.0
            if results_face.multi_face_landmarks:
                face_data["count"] = len(results_face.multi_face_landmarks)
                face_data["turned_away"] = False
                face_data["no_face"] = False
                face_data["eye_alert"] = False
                for face_landmarks in results_face.multi_face_landmarks:
                    left_eye = face_landmarks.landmark[33]
                    right_eye = face_landmarks.landmark[263]
                    dx = abs(left_eye.x - right_eye.x)
                    dy = abs(left_eye.y - right_eye.y)
                    angle = np.degrees(np.arctan(dy/dx if dx != 0 else 0))
                    if angle > TURN_AWAY_ANGLE:
                        face_data["turned_away"] = True

                    # Eye gaze
                    left_iris = face_landmarks.landmark[468]
                    right_iris = face_landmarks.landmark[473]
                    gaze_x = (left_iris.x + right_iris.x)/2
                    gaze_history.append(gaze_x)
                    if len(gaze_history) > 1:
                        face_data["eye_velocity"] = np.mean(np.abs(np.diff(list(gaze_history))))
                        if gaze_x < 0.35 or gaze_x > 0.65:
                            face_data["eye_alert"] = True

                    # Blink detection
                    ear = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE_IDX, RIGHT_EYE_IDX)
                    if ear < EAR_THRESH:
                        blink_counter += 1
                    else:
                        if blink_counter >= EAR_CONSEC_FRAMES:
                            total_blinks += 1
                        blink_counter = 0
                no_face_start = None
            else:
                if no_face_start is None:
                    no_face_start = time.time()
                elif time.time() - no_face_start > 2:
                    face_data["count"] = 0
                    face_data["turned_away"] = False
                    face_data["no_face"] = True
                    face_data["eye_alert"] = False
                else:
                    face_data["count"] = 0
                    face_data["turned_away"] = False
                    face_data["no_face"] = False
                    face_data["eye_alert"] = False

        # --- Hand detection ---
        with hand_lock:
            hand_alert = False
            if results_hands.multi_hand_landmarks:
                for hand_landmarks in results_hands.multi_hand_landmarks:
                    index_finger_tip = hand_landmarks.landmark[8]
                    x = int(index_finger_tip.x * iw)
                    y = int(index_finger_tip.y * ih)
                    if y > ih*0.6:
                        hand_alert = True
                        break

        time.sleep(0.05)

# =====================================
# 🔹 Micro Gesture & Holistic thread
# =====================================
def holistic_thread(frame_getter):
    global gesture_alert
    while running:
        frame = frame_getter()
        if frame is None:
            time.sleep(0.05)
            continue
        frame_rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
        results = mp_holistic.process(frame_rgb)

        with gesture_lock:
            gesture_alert = False
            if results.left_hand_landmarks:
                for lm in results.left_hand_landmarks.landmark:
                    if lm.y > 0.6:
                        gesture_alert = True
                        break
            if results.right_hand_landmarks and not gesture_alert:
                for lm in results.right_hand_landmarks.landmark:
                    if lm.y > 0.6:
                        gesture_alert = True
                        break
            # Additional rules like hand-to-ear gestures can be added here
        time.sleep(0.05)

# =====================================
# 🔹 Main camera loop
# =====================================
cap = cv2.VideoCapture(0)
current_frame = None

print("[🎥] Camera started... Press 'q' to quit.")

def get_frame():
    return current_frame.copy() if current_frame is not None else None

# Start threads
threading.Thread(target=yolo_thread, args=(get_frame,), daemon=True).start()
threading.Thread(target=facemesh_thread, args=(get_frame,), daemon=True).start()
threading.Thread(target=holistic_thread, args=(get_frame,), daemon=True).start()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    current_frame = frame.copy()
    current_alerts.clear()

    # ------------------ FACE ALERTS ------------------
    with face_lock:
        face_alert = False
        distraction = (face_data["turned_away"] or face_data["eye_alert"]) and (voice_active or (time.time() - last_voice_time < SILENCE_TIMEOUT))
        if face_data["count"] > 1:
            face_alert = True
            current_alerts.add("⚠️ Multiple faces detected!")
        elif distraction:
            face_alert = True
            current_alerts.add("⚠️ Distraction detected! Looking away while talking")
        elif face_data["no_face"]:
            face_alert = True
            current_alerts.add("⚠️ No person detected!")

    # ------------------ VOICE ALERTS ------------------
    voice_alert = voice_active or (time.time() - last_voice_time < SILENCE_TIMEOUT)
    if voice_alert and not distraction:
        current_alerts.add("⚠️ Someone is talking!")

    # ------------------ YOLO ALERTS ------------------
    with yolo_lock:
        results_yolo = yolo_results
    yolo_alert = False
    annotated = frame.copy()
    if results_yolo:
        scale_x = frame.shape[1] / 320
        scale_y = frame.shape[0] / 240
        for r in results_yolo.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = r
            cls_name = yolo_model.names[int(cls)]
            if cls_name in ['cell phone', 'laptop'] and conf > 0.7:
                yolo_alert = True
                current_alerts.add(f"⚠️ {cls_name.upper()} detected!")
            cv2.rectangle(annotated, (int(x1*scale_x), int(y1*scale_y)), (int(x2*scale_x), int(y2*scale_y)), (0,255,0), 2)

    # ------------------ HAND ALERTS ------------------
    with hand_lock:
        if hand_alert:
            current_alerts.add("⚠️ Hand on mouse/keyboard detected!")

    # ------------------ MICRO GESTURE ALERTS ------------------
    with gesture_lock:
        if gesture_alert:
            current_alerts.add("⚠️ Suspicious micro gesture detected!")

    # ------------------ Overlay alerts ------------------
    y_offset = 60
    for alert_text in current_alerts:
        cv2.putText(annotated, alert_text, (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        y_offset += 40

    with face_lock:
        cv2.putText(annotated, f"Faces: {face_data['count']}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(annotated, f"Blinks: {total_blinks}", (20, y_offset+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(annotated, f"Gaze Vel: {face_data['eye_velocity']:.3f}", (20, y_offset+60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.imshow("Focus Detection Upgraded", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break

cap.release()
cv2.destroyAllWindows()
stop_listen(wait_for_stop=False)
print("[🛑] Program ended.")
