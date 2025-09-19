import face_recognition
import cv2
import pickle
import os
import yaml
from datetime import datetime

# Load configuration
with open("configs/gate.yaml", "r") as f:
    cfg = yaml.safe_load(f)

cam_cfg = cfg["camera"]

# Open camera with GStreamer pipeline
dispW = 640
dispH = 480
flip = 2
GSTREAMER_PIPELINE = (
    'nvarguscamerasrc ! '
    'video/x-raw(memory:NVMM), width=3264, height=2464, format=NV12, framerate=21/1 ! '
    'nvvidconv flip-method=' + str(flip) + ' ! '
    'video/x-raw, width=' + str(dispW) + ', height=' + str(dispH) + ', format=BGRx ! '
    'videoconvert ! '
    'video/x-raw, format=BGR ! '
    'appsink'
)

cam = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)
if not cam.isOpened():
    print("Could not open camera with GStreamer pipeline.")
    exit()

# Load face encodings
with open("train.pkl", "rb") as f:
    known_encodings = pickle.load(f)
    known_names = pickle.load(f)

# Load Haar Cascade for face detection
#face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
face_cascade = cv2.CascadeClassifier('/home/alex/Desktop/face-gate/cascade/face.xml')

# Logging setup
log_path = cfg["logging"]["detections_csv"].replace("day1", "live")
os.makedirs(os.path.dirname(log_path), exist_ok=True)
log_file = open(log_path, "w", newline="")
log_file.write("timestamp,name,x,y,w,h\n")

# UI setup
font = cv2.FONT_HERSHEY_SIMPLEX
recognized_people = set()

print("Live camera started. Press 'q' to quit.")

while True:
    ret, frame = cam.read()
    if not ret:
        print("No frame received from camera.")
        break

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Use Haar Cascade to detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        # Get the face region of interest (ROI)
        face_roi = frame[y:y+h, x:x+w]
        rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        
        # Get face encodings for the detected face
        encodings = face_recognition.face_encodings(rgb_face)
        
        name = "Unknown"
        if encodings:
            matches = face_recognition.compare_faces(
                known_encodings, encodings[0],
                tolerance=cfg["recognition"]["match_threshold"]
            )
            if True in matches:
                first_match_index = matches.index(True)
                name = known_names[first_match_index]
                recognized_people.add(name)

        # Draw rectangle and name label
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, name, (x, y - 10), font, 0.9, (255, 255, 255), 2)

        # Log detection
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_file.write(f"{timestamp},{name},{x},{y},{w},{h}\n")

    # Show frame
    cv2.imshow("Live Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Summary and cleanup ===
print("\n=== Final Summary ===")
print("Recognized people:")
for person in recognized_people:
    print("-", person)
print(f"\n{len(recognized_people)} faces were recognized.")

cam.release()
cv2.destroyAllWindows()
log_file.close()