import cv2
import numpy as np

from camera.webcam import Webcam
from face.detector import FaceDetector
from face.landmarks import FaceLandmarkDetector
from utils.fps import FPSCounter
from vision.head_pose_estimator import HeadPoseEstimator
from vision.eye_features_extractor import EyeFeatureExtractor


def main():
    webcam = Webcam()
    face_detector = FaceDetector()
    landmark_detector = FaceLandmarkDetector()
    fps_counter = FPSCounter()
    eye_extractor = EyeFeatureExtractor()

    while True:
        frame = webcam.read()
        bbox = face_detector.detect(frame)
        landmarks = landmark_detector.detect(frame)
        fps = fps_counter.update()
        
        if bbox:
            cv2.rectangle(
                frame,
                (bbox.x, bbox.y),
                (bbox.x + bbox.w, bbox.y + bbox.h),
                (0, 255, 0),
                2,
            )

        if landmarks is not None:
            for (x, y) in landmarks:
                cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)

            pose_estimator = HeadPoseEstimator(image_size=(frame.shape[1], frame.shape[0]))
            pose = pose_estimator.estimate(landmarks_2d=landmarks)
            if pose:
                cv2.putText(
                    frame,
                    f"Yaw: {pose['yaw']:.1f}  Pitch: {pose['pitch']:.1f}  Roll: {pose['roll']:.1f}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

            eye_features = eye_extractor.extract(landmarks, frame)

            if eye_features.is_blinking:
                continue  # skip frame

            feature_vector = np.concatenate([
            eye_features.pupil_center,
            [eye_features.ear],
            eye_features.corner_vector,
            [pose['yaw'], pose['pitch'], pose['roll']]
            ])

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Eye Gaze Tracking - Face Landmarks", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break


    webcam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
