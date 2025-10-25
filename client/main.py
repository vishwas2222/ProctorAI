#!/usr/bin/env python3
"""
ProctorAI client - corrected and cross-platform main.py

Changes:
- Removed direct dependency on winsound; implemented cross-platform beep fallback.
- Added robust try/cept around YOLO inference and microphone initialization.
- Improved thread-safety and cleanup on exit.
- Kept original detection logic, thresholds, and UI overlays.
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

import cv2
import numpy as np
import torch
import speech_recognition as sr
from ultralytics import YOLO
import mediapipe as mp

# =====================================
# 🔹 Cross-platform beep utility
# =====================================
def beep_once():
    """
    Cross-platform single beep:
    - Windows: use winsound if available
    - Linux: try paplay (PulseAudio), aplay, or fallback to ASCII bell
    - macOS: try afplay or fallback to ASCII bell
    """
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(900, 300)
            return
    except Exception:
        pass

    # Linux / macOS fallbacks
    # Try paplay (common on Fedora), then aplay, then afplay (mac), then ASCII bell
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
            except Exception:
                continue

    # macOS afplay
    if platform.system() == "Darwin":
        for path in ["/System/Library/Sounds/Glass.aiff", "/System/Library/Sounds/Pop.aiff"]:
            if os.path.exists(path):
                try:
                    subprocess.run(["afplay", path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except Exception:
                    pass

    # Final fallback: ASCII bell
    sys.stdout.write("\a")
    sys.stdout.flush()

# =====================================
# 🔹 Initialize models (YOLO + MediaPipe)
# =====================================
yolo_model = None
try:
    # attempt to load YOLO model - user had 'yolov8n.pt' originally
    yolo_model = YOLO("yolov8n.pt")
except Exception as e:
    print("[⚠️] Warning: Could not load YOLO model:", e)
    print("Continuing without YOLO object detection (YOLO alerts will be disabled).")

device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    if yolo_model is not None:
        # Ultralytics API variations: use .to if available, else move underlying model
        try:
            yolo_model.to(device)
        except Exception:
            try:
                yolo_model.model.to(device)
            except Exception:
                pass
except Exception:
    pass

mp_face = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=3)
mp_hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# =====================================
# 🔹 Global flags & locks
# =====================================
running = True

voice_active = False
last_voice_time = 0.0

face_data = {
    "count": 0,
    "turned_away": False,
    "no_face": False,
    "eye_alert": False,
    "blink": 0,
    "eye_velocity": 0.0,
}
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
        A = np.linalg.norm(points[1] - points[5])
        B = np.linalg.norm(points[2] - points[4])
        C = np.linalg.norm(points[0] - points[3])
        # protect divide by zero
        if C == 0:
            return 0.0
        return (A + B) / (2.0 * C)

    left = np.array([[landmarks[i].x, landmarks[i].y] for i in left_indices])
    right = np.array([[landmarks[i].x, landmarks[i].y] for i in right_indices])
    return (ear(left) + ear(right)) / 2.0

# =====================================
# 🔹 Continuous beep thread
# =====================================
last_alert_state = False

def beep_thread():
    global last_alert_state, yolo_results
    while running:
        alert_state = False
        # Combine alerts
        with face_lock:
            if face_data["turned_away"] or face_data["eye_alert"] or face_data["no_face"]:
                alert_state = True
        with hand_lock:
            if hand_alert:
                alert_state = True
        with gesture_lock:
            if gesture_alert:
                alert_state = True

        # YOLO checks
        if yolo_model is not None:
            with yolo_lock:
                if yolo_results is not None:
                    try:
                        # results.boxes.data may exist depending on ultralytics version
                        boxes_data = getattr(yolo_results.boxes, "data", None)
                        if boxes_data is None:
                            # try another attribute
                            boxes_data = getattr(yolo_results.boxes, "xyxy", None)
                        if boxes_data is not None:
                            # normalize to list of lists if necessary
                            if hasattr(boxes_data, "tolist"):
                                rows = boxes_data.tolist()
                            else:
                                # attempt to iterate
                                rows = list(boxes_data)
                            for r in rows:
                                # r expected to contain x1,y1,x2,y2,conf,cls in some form
                                try:
                                    # When using .data.tolist() earlier user had [x1,y1,x2,y2,conf,cls]
                                    x1, y1, x2, y2, conf, cls = r[:6]
                                except Exception:
                                    continue
                                cls_name = None
                                try:
                                    cls_name = yolo_model.names[int(cls)]
                                except Exception:
                                    cls_name = str(cls)
                                if cls_name in ["cell phone", "laptop"] and float(conf) > 0.7:
                                    alert_state = True
                                    break
                    except Exception:
                        # if any error inspecting YOLO results, ignore and continue
                        pass

        # decide beep
        if alert_state and not last_alert_state:
            try:
                beep_once()
            except Exception:
                # silent failure allowed
                pass
        last_alert_state = alert_state
        time.sleep(0.12)


# Start beep thread
threading.Thread(target=beep_thread, daemon=True).start()

# =====================================
# 🔹 Non-blocking voice detection
# =====================================
def start_voice_listener():
    """
    Returns the stop_listening function from speech_recognition.
    If microphone is not available, returns a dummy function that does nothing.
    """
    global voice_active, last_voice_time
    recognizer = sr.Recognizer()
    try:
        mic = sr.Microphone()
    except Exception as e:
        print("[⚠️] Microphone not available or accessible:", e)
        def dummy_stop(wait_for_stop=True):
            return
        return dummy_stop

    # adjust for ambient noise (short)
    with mic as source:
        try:
            recognizer.adjust_for_ambient_noise(source, duration=1)
        except Exception:
            pass

    def callback(recognizer_inst, audio):
        global voice_active, last_voice_time
        try:
            text = recognizer_inst.recognize_google(audio)
            if text and text.strip():
                voice_active = True
                last_voice_time = time.time()
                print(f"[Voice] Detected: {text}")
        except Exception:
            # not recognized -> no voice flag set here; main loop uses timeout check
            pass

    try:
        stop_listen = recognizer.listen_in_background(mic, callback)
        return stop_listen
    except Exception as e:
        print("[⚠️] Failed to start background listener:", e)
        def dummy_stop(wait_for_stop=True):
            return
        return dummy_stop

stop_listen = start_voice_listener()

# =====================================
# 🔹 YOLO detection thread
# =====================================
def yolo_thread(frame_getter):
    global yolo_results, yolo_model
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
        small_frame = cv2.resize(frame, (320, 240))
        if yolo_model is None:
            time.sleep(0.05)
            continue
        try:
            # Inference - quiet mode
            results = yolo_model(small_frame, verbose=False)
            if results and len(results) > 0:
                with yolo_lock:
                    yolo_results = results[0]
        except Exception as e:
            # print but don't crash thread
            # print("[⚠️] YOLO inference error:", e)
            with yolo_lock:
                yolo_results = None
        time.sleep(0.05)


# =====================================
# 🔹 FaceMesh + Hand + Eye gaze + Blink thread
# =====================================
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
        # use smaller image for speed
        small_rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
        try:
            results_face = mp_face.process(small_rgb)
        except Exception:
            results_face = None
        try:
            results_hands = mp_hands.process(small_rgb)
        except Exception:
            results_hands = None

        # --- Face detection & gaze / blink ---
        with face_lock:
            face_data["eye_velocity"] = 0.0
            if results_face and getattr(results_face, "multi_face_landmarks", None):
                faces = results_face.multi_face_landmarks
                face_data["count"] = len(faces)
                face_data["turned_away"] = False
                face_data["no_face"] = False
                face_data["eye_alert"] = False

                for face_landmarks in faces:
                    # safe indexing: protect if landmarks missing
                    try:
                        nose = face_landmarks.landmark[1]
                        left_eye = face_landmarks.landmark[33]
                        right_eye = face_landmarks.landmark[263]
                        head_yaw = (right_eye.x - left_eye.x) / 2 - (nose.x - 0.5)
                        if head_yaw < -0.15 or head_yaw > 0.15:
                            face_data["turned_away"] = True
                    except Exception:
                        pass

                    # Eye gaze velocity and iris positions (refined landmarks)
                    try:
                        left_iris = face_landmarks.landmark[468]
                        right_iris = face_landmarks.landmark[473]
                        gaze_x = (left_iris.x + right_iris.x) / 2
                        gaze_history.append(gaze_x)
                        if len(gaze_history) > 1:
                            face_data["eye_velocity"] = float(np.mean(np.abs(np.diff(list(gaze_history)))))
                        if gaze_x < 0.35 or gaze_x > 0.65:
                            face_data["eye_alert"] = True
                    except Exception:
                        pass

                    # Blink detection using EAR
                    try:
                        ear = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE_IDX, RIGHT_EYE_IDX)
                        if ear < EAR_THRESH:
                            blink_counter += 1
                        else:
                            if blink_counter >= EAR_CONSEC_FRAMES:
                                total_blinks += 1
                            blink_counter = 0
                    except Exception:
                        pass

                no_face_start = None
            else:
                # no face detected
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
            if results_hands and getattr(results_hands, "multi_hand_landmarks", None):
                for hand_landmarks in results_hands.multi_hand_landmarks:
                    try:
                        index_finger_tip = hand_landmarks.landmark[8]
                        # map to original frame coordinates
                        x = int(index_finger_tip.x * iw)
                        y = int(index_finger_tip.y * ih)
                        if y > ih * 0.6:
                            hand_alert = True
                            break
                    except Exception:
                        continue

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
        small_rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
        try:
            results = mp_holistic.process(small_rgb)
        except Exception:
            results = None

        with gesture_lock:
            gesture_alert = False
            try:
                if results and getattr(results, "left_hand_landmarks", None):
                    for lm in results.left_hand_landmarks.landmark:
                        if lm.y > 0.6:
                            gesture_alert = True
                            break
                if results and getattr(results, "right_hand_landmarks", None) and not gesture_alert:
                    for lm in results.right_hand_landmarks.landmark:
                        if lm.y > 0.6:
                            gesture_alert = True
                            break
            except Exception:
                gesture_alert = False

        time.sleep(0.05)


# =====================================
# 🔹 Main camera loop
# =====================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[❌] Error: Could not open camera. Exiting.")
    running = False

current_frame = None

print("[🎥] Camera started... Press 'q' to quit.")

def get_frame():
    # safe copy accessor
    return current_frame.copy() if current_frame is not None else None

# Start worker threads
threading.Thread(target=yolo_thread, args=(get_frame,), daemon=True).start()
threading.Thread(target=facemesh_thread, args=(get_frame,), daemon=True).start()
threading.Thread(target=holistic_thread, args=(get_frame,), daemon=True).start()

try:
    while running:
        ret, frame = cap.read()
        if not ret:
            print("[⚠️] Frame read failed, stopping.")
            break
        current_frame = frame.copy()
        current_alerts.clear()

        # ------------------ FACE ALERTS ------------------
        with face_lock:
            distraction = (face_data["turned_away"] or face_data["eye_alert"]) and (voice_active or (time.time() - last_voice_time < SILENCE_TIMEOUT))
            if face_data["count"] > 1:
                current_alerts.add("⚠️ Multiple faces detected!")
            elif distraction:
                current_alerts.add("⚠️ Distraction detected! Looking away while talking")
            elif face_data["no_face"]:
                current_alerts.add("⚠️ No person detected!")

        # ------------------ VOICE ALERTS ------------------
        if voice_active or (time.time() - last_voice_time < SILENCE_TIMEOUT):
            current_alerts.add("⚠️ Someone is talking!")

        # ------------------ YOLO ALERTS ------------------
        with yolo_lock:
            results_yolo = yolo_results
        annotated = frame.copy()
        if results_yolo is not None and yolo_model is not None:
            try:
                # compute scaling from 320x240 -> original frame size
                scale_x = frame.shape[1] / 320
                scale_y = frame.shape[0] / 240
                boxes_data = getattr(results_yolo.boxes, "data", None)
                if boxes_data is None:
                    boxes_data = getattr(results_yolo.boxes, "xyxy", None)
                rows = boxes_data.tolist() if hasattr(boxes_data, "tolist") else list(boxes_data)
                for r in rows:
                    try:
                        x1, y1, x2, y2, conf, cls = r[:6]
                    except Exception:
                        continue
                    cls_name = None
                    try:
                        cls_name = yolo_model.names[int(cls)]
                    except Exception:
                        cls_name = str(cls)
                    if cls_name in ["cell phone", "laptop"] and float(conf) > 0.7:
                        current_alerts.add(f"⚠️ {cls_name.upper()} detected!")
                    cv2.rectangle(
                        annotated,
                        (int(x1 * scale_x), int(y1 * scale_y)),
                        (int(x2 * scale_x), int(y2 * scale_y)),
                        (0, 255, 0),
                        2,
                    )
            except Exception:
                pass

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
            cv2.putText(annotated, alert_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y_offset += 40

        with face_lock:
            cv2.putText(annotated, f"Faces: {face_data['count']}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(annotated, f"Blinks: {total_blinks}", (20, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated, f"Gaze Vel: {face_data['eye_velocity']:.3f}", (20, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Focus Detection Upgraded", annotated)

        # reset transient voice flag if too old
        if voice_active and (time.time() - last_voice_time > SILENCE_TIMEOUT):
            voice_active = False

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            running = False
            break

except KeyboardInterrupt:
    running = False
    print("\n[🛑] Interrupted by user.")

finally:
    # cleanup
    try:
        stop_listen(wait_for_stop=False)
    except Exception:
        try:
            stop_listen()
        except Exception:
            pass
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
    running = False
    print("[🛑] Program ended.")
