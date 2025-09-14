import cv2
import face_recognition
import sys, os
import pickle
import time
import csv
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from datetime import datetime
from facegate.track import SimpleTracker

with open("configs/gate.yaml") as f:
    cfg = yaml.safe_load(f)

cam_cfg = cfg["camera"]
if cam_cfg["source"] == "usb":
    cam = cv2.VideoCapture(cam_cfg["index"])
elif cam_cfg["source"] == "video_file":
    cam = cv2.VideoCapture(cam_cfg["video_file"])
else:
    raise ValueError("Invalid camera source in config.")

with open('train.pkl', 'rb') as f:
    Names = pickle.load(f)
    Encodings = pickle.load(f)

roi = cfg["roi"]
x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]

log_path = cfg["logging"]["detections.csv"]
os.makedirs(os.path.dirname(log_path), exist_ok = True)
log_file = open(log_path, mode='w', newline='')
log_writer = csv.writer(log_file)
log_writer.writerow(["timestamp", "track_id", "name", "top", "right", "bottom", "left"])

fpsReport = 0
font = cv2.FONT_HERSHEY_SIMPLEX
#track_id_counter = 0
scaleFactor = 0.25
timeStamp = time.time()
tracker = SimpleTracker()
track_recognition = {}
#roi = {'x': 200, 'y': 120, 'w': 880, 'h': 520}

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frameRoi = frame[y:y+h, x:x+w]
    frameSmall = cv2.resize(frameRoi, (0, 0), fx=scaleFactor, fy=scaleFactor)
    frameRGB = cv2.cvtColor(frameSmall, cv2.COLOR_BGR2RGB)

    facePositions = face_recognition.face_locations(frameRGB, model='cnn')
    allEncodings = face_recognition.face_encodings(frameRGB, facePositions)

    detections = []
    for (top, right, bottom, left) in facePositions:
        top = int(top / scaleFactor) + y
        right = int(right / scaleFactor) + x
        bottom = int(bottom / scaleFactor) + y
        left = int(left / scaleFactor) + x
        detections.append((top, right, bottom, left))

    # --- Update tracker ---
    tracks = tracker.update(detections)

    # --- Loop over tracks ---
    for track_id, track in tracks.items():
        top, right, bottom, left = track["bbox"]

        # Recognize once per track
        if track_id not in track_recognition:
            face_crop = frame[top:bottom, left:right]
            try:
                face_crop_resized = cv2.resize(face_crop, (0, 0), fx=scaleFactor, fy=scaleFactor)
                face_rgb = cv2.cvtColor(face_crop_resized, cv2.COLOR_BGR2RGB)
            except:
                continue

            encs = face_recognition.face_encodings(face_rgb)
            if encs:
                face_encoding = encs[0]
                dists = face_recognition.face_distance(Encodings, face_encoding)
                min_dist = min(dists)
                if min_dist < cfg.get("recognition", {}).get("match_threshold", 0.45):
                    match_idx = dists.tolist().index(min_dist)
                    name = Names[match_idx]
                else:
                    name = "Unknown"
                track_recognition[track_id] = (name, round(min_dist, 3), False)
            else:
                continue

        name, confidence, alerted = track_recognition[track_id]

        # Draw box and label
        label = f"{name} (ID:{track_id})"
        color = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, top - 6), font, 0.6, color, 2)

        # Alert once per unknown
        if name == "Unknown" and not alerted:
            print(f"[ALERT] Unknown ID {track_id}")
            track_recognition[track_id] = (name, confidence, True)

            log_writer.writerow([
                datetime.now().isoformat(),
                track_id,
                name,
                top, right, bottom, left
            ])

    dt = time.time() - timeStamp
    fps = 1 / dt
    fpsReport = .90 * fpsReport + .1 * fps
    timeStamp = time.time()

    # FPS overlay
    cv2.rectangle(frame, (0, 0), (100, 40), (0, 0, 255), -1)
    cv2.putText(frame, f'{round(fpsReport, 1)}fps', (0, 25), font, .75, (0, 255, 255), 2)

    # Draw ROI
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 1)

    cv2.imshow('Face Gate - Live', frame)
    cv2.moveWindow('Face Gate - Live', 0, 0)

    if cv2.waitKey(1) == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
log_file.close()