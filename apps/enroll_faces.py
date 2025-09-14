import face_recognition
import os
import pickle
from glob import glob

IMAGE_FOLDER = "data/faces"
OUTPUT_FILE = "train.pkl"


# 1. Load existing train.pkl
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "rb") as f:
        existing_names = pickle.load(f)
        existing_encodings = pickle.load(f)
    print(f"Loaded {len(existing_names)} existing faces from {OUTPUT_FILE}")
else:
    existing_names = []
    existing_encodings = []

# Dictionary to store multiple encodings per name
face_db = {}
for name, enc in zip(existing_names, existing_encodings):
    face_db.setdefault(name, []).append(enc)

# 2. Scan new images in folder

for image_path in glob(f"{IMAGE_FOLDER}/*.*"):
    filename = os.path.basename(image_path)
    name = filename.split("_")[0].capitalize()

    img = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(img)

    if len(encodings) == 0:
        print(f"No face found in {filename}")
        continue

    face_encoding = encodings[0]
    face_db.setdefault(name, []).append(face_encoding)
    print(f"Added encoding for {name} from {filename}")

# 3. Flatten and save
flat_names = []
flat_encodings = []
for name, enc_list in face_db.items():
    for enc in enc_list:
        flat_names.append(name)
        flat_encodings.append(enc)

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(flat_names, f)
    pickle.dump(flat_encodings, f)

print(f"\nSaved {len(flat_names)} total encodings for {len(face_db)} people to {OUTPUT_FILE}")