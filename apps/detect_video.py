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

# Recognition tracking
recognized_names = set()
track_recognition_history = {}
track_id_counter = 0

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
        track_id = track_id_counter
        track_id_counter += 1

        face_roi = frame[y:y+h, x:x+w]
        rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb_face)

        name = "Unknown"
        if encodings:
            matches = face_recognition.compare_faces(
                known_encodings, encodings[0],
                tolerance=cfg["recognition"]["match_threshold"]
            )
            if True in matches:
                match_idx = matches.index(True)
                name = known_names[match_idx]

        if track_id not in track_recognition_history:
            track_recognition_history[track_id] = []
        track_recognition_history[track_id].append(name)

        # Draw box and label
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, name, (x, y - 10), font, 0.9, (255, 255, 255), 2)

        # Log detection
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_writer.write(f"{timestamp},{name},{x},{y},{w},{h}\n")

    if show_fps:
        fps = int(cam.get(cv2.CAP_PROP_FPS))
        cv2.putText(frame, f"FPS: {fps}", (10, 30), font, 0.8, (0, 255, 0), 2)

    cv2.imshow(cfg["ui"]["window_name"], frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Final summary
for track_id, names in track_recognition_history.items():
    for name in names:
        if name != "Unknown":
            recognized_names.add(name)
            break

print("\n--- Final Summary ---")
print("Recognized people:")
for name in sorted(recognized_names):
    print("-", name)

print(f"\n{len(recognized_names)} faces were recognized.")

# Cleanup
cam.release()
cv2.destroyAllWindows()
log_file.close()
