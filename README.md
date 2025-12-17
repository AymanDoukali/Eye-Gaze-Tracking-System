# Eye-gaze-Tracking-System

A hybrid computer vision system that estimates eye gaze coordinates on a screen.

## Step 1 – Face Detection

- Real-time webcam capture using OpenCV
- CNN-based face detection using MediaPipe
- Runs at ~160 FPS on CPU
- Modular, reusable architecture

## Step 2 - Face Landmarks detection

- MediaPipe Face Mesh for 468 3D face landmarks
- Runs at ~70 FPS on CPU

## Step 3 - Head Pose Estimation

- Uses classical computer vision geometry to determine the position of the user's head in 3D space.

- Maps a selection of stable 2D facial landmarks (from the webcam) to a canonical 3D face model.

- Recovers the pose by solving the Perspective-n-Point (PnP) problem, which calculates the rotation and translation of the head relative to the camera.

- Outputs Yaw, Pitch, and Roll angles to quantify exactly how the head is tilted or turned.

## Step 4 - Eye Features Extraction

- Computes Eye Aspect Ratio (EAR) to detect blinking.

- Estimates pupil center using image processing techniques.

- Extracts normalized eye images for further analysis.

- Computes feature vectors representing eye characteristics.

## Step 5 - Gaze Mapping & Calibration

- Automatically detects screen resolution and guides the user through a grid-based sequence, capturing multi-frame feature vectors per target to minimize input noise.

- Learns a mapping from high-dimensional eye-head features to precise (x, y) screen coordinates using a supervised dataset.

- Synthesizes head pose, pupil centroids, and corner vectors. The system supports multiple configurations, including **per-eye** tracking or **combined-eye** models.

- Trains and compares various regression architectures—including **Linear**, **Ridge**, and **Multilayer Perceptron (MLP)**—to find the optimal balance between accuracy and inference speed.

- Applies StandardScaler normalization and L2 regularization to prevent overfitting, using cross-validation to select the most reliable mapping for each specific user and environment.
