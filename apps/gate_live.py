import cv2
import pickle
import yaml
import os
from datetime import datetime

# Load configuration
with open('configs/gate.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

cam_cfg = cfg["camera"]
cam = cv2.VideoCapture(cam_cfg["video_file"])

# Load face encodings
with open('train.pkl', 'rb') as f:
    encodings = pickle.load(f)

face_cascade = cv2.CascadeClassifier(cfg["detection"]["cascade_path"])

log_path = cfg["logging"]["detections_csv"]
os.makedirs(os.path.dirname(log_path), exist_ok=True)
log_file = open(log_path, 'w', newline='')
log_writer = log_file

# UI
show_fps = cfg["ui"]["show_fps"]
font = cv2.FONT_HERSHEY_SIMPLEX

# Frame loop
while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the whole frame (no cropping)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=cfg["detection"]["scale_factor"],
        minNeighbors=cfg["detection"]["min_neighbors"],
        minSize=(cfg["detection"]["min_face_height"], cfg["detection"]["min_face_height"])
    )

    for (x, y, w, h) in faces:
        # Draw rectangle around each detected face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Optional: Add recognition logic here if needed using encodings

        # Logging example (timestamp only)
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_writer.write(f"{timestamp},detected_face,{x},{y},{w},{h}\n")

    if show_fps:
        fps = int(cam.get(cv2.CAP_PROP_FPS))
        cv2.putText(frame, f"FPS: {fps}", (10, 30), font, 0.8, (0, 255, 0), 2)

    cv2.imshow(cfg["ui"]["window_name"], frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
log_file.close()
