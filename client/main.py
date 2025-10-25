#!/usr/bin/env python3
"""
ProctorAI Client - Fully integrated with robust, cross-platform features.
This version combines the user's enhanced error handling and cross-platform
support with the backend networking component.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import platform
import subprocess
import sys
import time
import threading
from collections import deque
from datetime import datetime  # 👈 New import for timestamping
import queue                 # 👈 New import for data transfer
import requests              # 👈 New import for networking

import cv2
import numpy as np
import torch
import speech_recognition as sr
from ultralytics import YOLO
import mediapipe as mp

# =====================================
# 🔹 Configuration (✨ INTEGRATED ✨)
# =====================================
SERVER_URL = "http://127.0.0.1:5000/log_data"
STUDENT_ID = "student_001"  # This would be dynamic in a real app

# =====================================
# 🔹 Cross-platform beep utility
# =====================================
def beep_once():
    """Cross-platform single beep."""
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(900, 300)
            return
    except Exception: pass
    sound_candidates = [
        ("/usr/share/sounds/freedesktop/stereo/complete.oga", "paplay"),
        ("/usr/share/sounds/freedesktop/stereo/complete.wav", "paplay"),
        ("/usr/share/sounds/alsa/Front_Center.wav", "aplay"),
    ]
    for path, player in sound_candidates:
        if os.path.exists(path):
            try:
                subprocess.run([player, path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except Exception: continue
    if platform.system() == "Darwin":
        for path in ["/System/Library/Sounds/Glass.aiff", "/System/Library/Sounds/Pop.aiff"]:
            if os.path.exists(path):
                try:
                    subprocess.run(["afplay", path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except Exception: pass
    sys.stdout.write("\a")
    sys.stdout.flush()

# =====================================
# 🔹 Initialize models (YOLO + MediaPipe)
# =====================================
yolo_model = None
try:
    yolo_model = YOLO("yolov8n.pt")
except Exception as e:
    print(f"[⚠️] Warning: Could not load YOLO model: {e}")
    print("    Continuing without object detection.")

device = "cuda" if torch.cuda.is_available() else "cpu"
if yolo_model:
    try:
        yolo_model.to(device)
    except Exception: pass

mp_face = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=3)
mp_hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# =====================================
# 🔹 Global flags, locks & Queues
# =====================================
running = True
data_to_send = queue.Queue()  # ✨ Queue for sending data to the server

voice_active = False
last_voice_time = 0.0

face_data = {"count": 0, "turned_away": False, "no_face": False, "eye_alert": False, "blink": 0, "eye_velocity": 0.0}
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
SILENCE_TIMEOUT = 4

# =====================================
# 🔹 Helper functions
# =====================================
def eye_aspect_ratio(landmarks, left_indices, right_indices):
    def ear(points):
        A = np.linalg.norm(points[1] - points[5])
        B = np.linalg.norm(points[2] - points[4])
        C = np.linalg.norm(points[0] - points[3])
        return 0.0 if C == 0 else (A + B) / (2.0 * C)
    left = np.array([[landmarks[i].x, landmarks[i].y] for i in left_indices])
    right = np.array([[landmarks[i].x, landmarks[i].y] for i in right_indices])
    return (ear(left) + ear(right)) / 2.0

# =====================================
# 🔹 Data sender thread (✨ INTEGRATED ✨)
# =====================================
def send_data_thread():
    """A dedicated thread to send data packets to the server."""
    while running:
        try:
            payload = data_to_send.get(timeout=1)
            requests.post(SERVER_URL, json=payload, timeout=5)
        except queue.Empty:
            continue
        except requests.exceptions.RequestException as e:
            print(f"[Network] Connection error: {e}")
        except Exception as e:
            print(f"[Network] An unexpected error occurred: {e}")

# =====================================
# 🔹 Worker Threads (Beep, Voice, Models)
# =====================================
# (Your excellent, robust worker threads are preserved below)
last_alert_state = False
def beep_thread():
    global last_alert_state, yolo_results
    while running:
        alert_state = face_data["turned_away"] or face_data["eye_alert"] or face_data["no_face"] or hand_alert or gesture_alert
        if yolo_model and yolo_results:
            with yolo_lock:
                try:
                    boxes_data = getattr(yolo_results.boxes, "data", yolo_results.boxes.xyxy)
                    rows = boxes_data.tolist()
                    for r in rows:
                        conf, cls = r[4], r[5]
                        cls_name = yolo_model.names[int(cls)]
                        if cls_name in ["cell phone", "laptop"] and float(conf) > 0.7:
                            alert_state = True
                            break
                except Exception: pass
        if alert_state and not last_alert_state:
            beep_once()
        last_alert_state = alert_state
        time.sleep(0.12)

def start_voice_listener():
    global voice_active, last_voice_time
    try:
        recognizer = sr.Recognizer()
        mic = sr.Microphone()
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
        def callback(recognizer_inst, audio):
            global voice_active, last_voice_time
            try:
                text = recognizer_inst.recognize_google(audio)
                if text and text.strip():
                    voice_active = True
                    last_voice_time = time.time()
                    print(f"[Voice] Detected: {text}")
            except Exception: pass
        return recognizer.listen_in_background(mic, callback)
    except Exception as e:
        print(f"[⚠️] Microphone not available: {e}")
        return lambda wait_for_stop=True: None

def yolo_thread(frame_getter):
    global yolo_results
    if not yolo_model: return
    frame_skip = 3
    count = 0
    while running:
        frame = frame_getter()
        if frame is None:
            time.sleep(0.05)
            continue
        count += 1
        if count % frame_skip != 0:
            time.sleep(0.03)
            continue
        try:
            results = yolo_model(cv2.resize(frame, (320, 240)), verbose=False)
            if results:
                with yolo_lock:
                    yolo_results = results[0]
        except Exception:
            with yolo_lock:
                yolo_results = None
        time.sleep(0.05)

def facemesh_thread(frame_getter):
    global face_data, hand_alert, gaze_history, blink_counter, total_blinks
    no_face_start = None
    LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
    while running:
        frame = frame_getter()
        if frame is None:
            time.sleep(0.05)
            continue
        ih, iw = frame.shape[:2]
        small_rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
        try:
            results_face = mp_face.process(small_rgb)
            results_hands = mp_hands.process(small_rgb)
        except Exception: continue
        with face_lock:
            face_data["eye_velocity"] = 0.0
            if results_face and results_face.multi_face_landmarks:
                faces = results_face.multi_face_landmarks
                face_data["count"] = len(faces)
                face_data.update({"turned_away": False, "no_face": False, "eye_alert": False})
                for face_landmarks in faces:
                    try:
                        nose, le, re = face_landmarks.landmark[1], face_landmarks.landmark[33], face_landmarks.landmark[263]
                        head_yaw = (re.x - le.x) / 2 - (nose.x - 0.5)
                        if abs(head_yaw) > 0.15: face_data["turned_away"] = True
                        li, ri = face_landmarks.landmark[468], face_landmarks.landmark[473]
                        gaze_x = (li.x + ri.x) / 2
                        gaze_history.append(gaze_x)
                        if len(gaze_history) > 1:
                            face_data["eye_velocity"] = float(np.mean(np.abs(np.diff(list(gaze_history)))))
                        if not (0.35 < gaze_x < 0.65): face_data["eye_alert"] = True
                        ear_val = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE_IDX, RIGHT_EYE_IDX)
                        if ear_val < EAR_THRESH: blink_counter += 1
                        else:
                            if blink_counter >= EAR_CONSEC_FRAMES: total_blinks += 1
                            blink_counter = 0
                    except Exception: pass
                no_face_start = None
            else:
                if no_face_start is None: no_face_start = time.time()
                elif time.time() - no_face_start > 2:
                    face_data.update({"count": 0, "turned_away": False, "no_face": True, "eye_alert": False})
                else:
                    face_data.update({"count": 0, "turned_away": False, "no_face": False, "eye_alert": False})
        with hand_lock:
            hand_alert = False
            if results_hands and results_hands.multi_hand_landmarks:
                for hand_landmarks in results_hands.multi_hand_landmarks:
                    try:
                        if hand_landmarks.landmark[8].y * ih > ih * 0.6:
                            hand_alert = True
                            break
                    except Exception: continue
        time.sleep(0.05)

def holistic_thread(frame_getter):
    global gesture_alert
    while running:
        frame = frame_getter()
        if frame is None: time.sleep(0.05); continue
        try:
            results = mp_holistic.process(cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB))
        except Exception: continue
        with gesture_lock:
            gesture_alert = False
            try:
                if results and (results.left_hand_landmarks or results.right_hand_landmarks):
                    all_landmarks = (results.left_hand_landmarks.landmark if results.left_hand_landmarks else []) + \
                                    (results.right_hand_landmarks.landmark if results.right_hand_landmarks else [])
                    if any(lm.y > 0.6 for lm in all_landmarks):
                        gesture_alert = True
            except Exception: pass
        time.sleep(0.05)

# =====================================
# 🔹 Main Program Execution
# =====================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[❌] Error: Could not open camera. Exiting.")
    running = False

current_frame = None
def get_frame(): return current_frame.copy() if current_frame is not None else None

# Start all worker threads
print("[🚀] Starting all threads...")
stop_listen = start_voice_listener()
threading.Thread(target=send_data_thread, daemon=True).start() # ✨ Start the sender thread
threading.Thread(target=beep_thread, daemon=True).start()
threading.Thread(target=yolo_thread, args=(get_frame,), daemon=True).start()
threading.Thread(target=facemesh_thread, args=(get_frame,), daemon=True).start()
threading.Thread(target=holistic_thread, args=(get_frame,), daemon=True).start()

print("[🎥] Camera started... Press 'q' to quit.")

try:
    while running:
        ret, frame = cap.read()
        if not ret:
            print("[⚠️] Frame read failed, stopping.")
            break
        current_frame = frame.copy()
        current_alerts.clear()

        # --- Aggregate Alerts (using your alert text) ---
        with face_lock:
            is_talking = voice_active or (time.time() - last_voice_time < SILENCE_TIMEOUT)
            distraction = (face_data["turned_away"] or face_data["eye_alert"]) and is_talking
            if face_data["count"] > 1: current_alerts.add("Multiple faces detected!")
            elif distraction: current_alerts.add("Distraction: Looking away while talking")
            elif face_data["no_face"]: current_alerts.add("No person detected!")
        if is_talking: current_alerts.add("Someone is talking!")
        
        annotated = frame.copy() # Start annotating frame early
        
        with yolo_lock:
            results_yolo = yolo_results # Local copy
        if results_yolo and yolo_model:
            try:
                scale_x, scale_y = frame.shape[1] / 320, frame.shape[0] / 240
                boxes = getattr(results_yolo.boxes, "data", results_yolo.boxes.xyxy).tolist()
                for r in boxes:
                    x1, y1, x2, y2, conf, cls_id = r[:6]
                    cls_name = yolo_model.names[int(cls_id)]
                    if cls_name in ["cell phone", "laptop"] and conf > 0.7:
                        current_alerts.add(f"{cls_name.upper()} detected!")
                    # Draw bounding boxes
                    cv2.rectangle(annotated, (int(x1*scale_x), int(y1*scale_y)), (int(x2*scale_x), int(y2*scale_y)), (0,255,0), 2)
            except Exception: pass

        with hand_lock:
            if hand_alert: current_alerts.add("Hand on mouse/keyboard detected!")
        with gesture_lock:
            if gesture_alert: current_alerts.add("Suspicious micro gesture detected!")

        # --- ✨ Package and send data via Queue ✨ ---
        with face_lock:
            metrics_payload = face_data.copy()
        metrics_payload['total_blinks'] = total_blinks
        payload = {
            "student_id": STUDENT_ID,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "alerts": sorted(list(current_alerts)), # Sort for consistent order
            "metrics": metrics_payload
        }
        data_to_send.put(payload)

        # --- Draw Overlays ---
        y_offset = 60
        for alert_text in sorted(list(current_alerts)):
            cv2.putText(annotated, f"⚠️ {alert_text}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y_offset += 40
        
        with face_lock:
            cv2.putText(annotated, f"Faces: {face_data['count']}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(annotated, f"Blinks: {total_blinks}", (20, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated, f"Gaze Vel: {face_data['eye_velocity']:.3f}", (20, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("ProctorAI Client", annotated)

        if voice_active and (time.time() - last_voice_time > SILENCE_TIMEOUT):
            voice_active = False
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n[🛑] Interrupted by user.")
finally:
    running = False
    print("[⚙️] Shutting down...")
    if 'stop_listen' in locals() and stop_listen:
        stop_listen(wait_for_stop=False)
    cap.release()
    cv2.destroyAllWindows()
    time.sleep(0.5) # Give threads a moment to exit gracefully
    print("[🛑] Program ended.")