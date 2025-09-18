import cv2
import pickle
import yaml
import os
from datetime import datetime
import face_recognition

# Load configuration
with open('configs/gate.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

cam_cfg = cfg["camera"]
cam = cv2.VideoCapture(cam_cfg["video_file"])

# Load face encodings
with open('train.pkl', 'rb') as f:
    known_encodings = pickle.load(f)
    known_names = pickle.load(f)

face_cascade = cv2.CascadeClassifier(cfg["detection"]["cascade_path"])

log_path = cfg["logging"]["detections_csv"]
os.makedirs(os.path.dirname(log_path), exist_ok=True)
log_file = open(log_path, 'w', newline='')
log_writer = log_file

# UI
show_fps = cfg["ui"]["show_fps"]
font = cv2.FONT_HERSHEY_SIMPLEX

# Sticky recognition setup
recognized_names = set()
total_detections = 0
track_recognition_history = {}

# Frame loop
frame_id = 0
while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=cfg["detection"]["scale_factor"],
        minNeighbors=cfg["detection"]["min_neighbors"],
        minSize=(cfg["detection"]["min_face_height"], cfg["detection"]["min_face_height"])
    )

    for (x, y, w, h) in faces:
        track_id = f"{x}_{y}_{w}_{h}"

        # Sticky recognition: reuse prior name if already seen
        if track_id in track_recognition_history:
            name = track_recognition_history[track_id]
        else:
            # Fresh recognition
            face_roi = frame[y:y+h, x:x+w]
            rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_face)

            name = "Unknown"
            if encodings:
                matches = face_recognition.compare_faces(
                    known_encodings,
                    encodings[0],
                    tolerance=cfg["recognition"]["match_threshold"]
                )
                if True in matches:
                    match_idx = matches.index(True)
                    name = known_names[match_idx]

            track_recognition_history[track_id] = name

        # Count recognized name only once
        if name != "Unknown":
            recognized_names.add(name)

        # Count total detections (only once per track_id)
        if frame_id == 0 or track_id not in track_recognition_history:
            total_detections += 1

        # Draw box and name
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, name, (x, y - 10), font, 0.9, (255, 255, 255), 2)

        # Log detections
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_writer.write(f"{timestamp},{name},{x},{y},{w},{h}\n")

    if show_fps:
        fps = int(cam.get(cv2.CAP_PROP_FPS))
        cv2.putText(frame, f"FPS: {fps}", (10, 30), font, 0.8, (0, 255, 0), 2)

    cv2.imshow(cfg["ui"]["window_name"], frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_id += 1

cam.release()
cv2.destroyAllWindows()
log_file.close()

# Summary
print("\n--- Summary ---")
print("Recognized people:")
for name in recognized_names:
    print("-", name)
print(f"\n{len(recognized_names)} out of {total_detections} detected faces were recognized.")
