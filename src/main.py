import cv2

from camera.webcam import Webcam
from face.detector import FaceDetector
from face.landmarks import FaceLandmarkDetector
from utils.fps import FPSCounter


def main():
    webcam = Webcam()
    face_detector = FaceDetector()
    landmark_detector = FaceLandmarkDetector()
    fps_counter = FPSCounter()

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
