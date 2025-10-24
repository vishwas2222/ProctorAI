from ultralytics import YOLO
import cv2

# Load YOLOv8 model (pretrained on COCO dataset)
model = YOLO('yolov8n.pt')

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run object detection
    results = model(frame)

    # Visualize detections
    annotated_frame = results[0].plot()
    cv2.imshow('Device Detection', annotated_frame)

    # Check for phones or laptops
    for result in results[0].boxes.data.tolist():
        x1, y1, x2, y2, conf, cls = result
        if model.names[int(cls)] in ['cell phone', 'laptop'] and conf > 0.6:
            print(f"⚠️ {model.names[int(cls)]} detected with {conf:.2f} confidence!")

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
