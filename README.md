## Face Recognition on Jetson Nano

This project demonstrates a face recognition system for the NVIDIA Jetson Nano, capable of recognizing individuals from both live camera feeds and pre-recorded videos. It uses a hybrid approach, combining a fast face detection algorithm with a more accurate face recognition model for real-time performance.

---

### Key Features
* **Live Camera Recognition:** Uses a GStreamer pipeline to access the Jetson Nano's camera, ensuring a stable and correctly formatted video stream.
* **Video File Recognition:** Processes pre-recorded video files for face detection and recognition.
* **Hybrid Detection Approach:** Employs a Haar Cascade classifier for quick and reliable face detection, which then feeds the face region to the `face_recognition` library for accurate identification.
* **Face Enrollment:** A dedicated script `enroll_faces.py` allows you to train the system on new faces and save the encodings to a `train.pkl` file for persistent storage.

---

### Project Structure
The project is organized into the following key files and folders:

* **'apps/'**: Contains the main Python scripts for face recognition.
    * 'cam_detect.py': The primary script for live camera face recognition.
    * 'detect_video.py': A script to perform face recognition on video files.
    * 'enroll_faces.py': The script used to train the model on new faces.
* **'configs/'**: Stores configuration files, such as `gate.yaml`, which defines camera settings, recognition parameters, and file paths.
* **'data/faces/'**: A directory for storing images of individuals to be enrolled in the system.
* **'train.pkl'**: The pickle file that stores the face encodings and names of known individuals after running the `enroll_faces.py` script.
* **'cascade/face.xml'**: The Haar Cascade classifier XML file used for face detection.

---

### Prerequisites
* **Hardware:** NVIDIA Jetson Nano Developer Kit.
* **Software:**
    * Ubuntu operating system (JetPack).
    * Python 3.6 or higher.
    * OpenCV with GStreamer support.
    * 'face_recognition' library.
    * 'dlib' library (a dependency of 'face_recognition').
    * 'PyYAML' library.
    * 'numpy'.

---

### How to Use

1.  **Set up the project:**
    * Clone this repository to your Jetson Nano.
    * Install the required Python libraries using pip.

2.  **Enroll Faces:**
    * Place images of the people you want to recognize in the 'data/faces/' directory. Name the images clearly (e.g., 'alex_1.jpg', 'rachel_2.png').
    * Run the enrollment script to generate the 'train.pkl' file: python3 apps/enroll_faces.py

3.  **Run Live Face Recognition:**
    * Ensure your camera is connected to the Jetson Nano.
    * Run the 'cam_detect.py' script. A live video feed will appear, and the system will attempt to recognize faces in real-time: python3 apps/cam_detect.py

4.  **Run on a Video File:**
    * Modify the 'gate.yaml' file to point the 'video_file' parameter to the path of your video file.
    * Run the 'detect_video.py' script to process the video: python3 apps/detect_video.py

---

### Example Output 1
* **Cam Detect Screen:**
   * <img width="502" height="476" alt="camdetect2" src="https://github.com/user-attachments/assets/4cb8c92a-8678-4cfe-8204-fd16ba2bc99b" />

* **Terminal Output:**
   * <img width="222" height="137" alt="terminaloutput" src="https://github.com/user-attachments/assets/986e2f39-f8d7-4d10-a17a-6ac4ddb80be9" />

### Example Output 2
* **Video Detect Screen:**
   * <img width="720" height="886" alt="screenshot4" src="https://github.com/user-attachments/assets/e35979c5-48ce-4263-9d09-a977e068b93d" />
   * Video Source: https://www.pexels.com/video/people-walking-to-escalators-9206569/
   * Names are fake, assigned by me for testing purposes
   * Guy on far right is not one of the people in train.pkl, therefore he is labeled with "Unknown"
* **Terminal Output:**
   * <img width="214" height="216" alt="output" src="https://github.com/user-attachments/assets/7f5113ba-0f06-4ebe-be2e-6bc71405d19d" />
