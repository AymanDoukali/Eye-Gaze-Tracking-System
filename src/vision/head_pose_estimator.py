from typing import Dict, Tuple
import numpy as np
import cv2

class HeadPoseEstimator:
    """
    Estimates head pose (Yaw, Pitch, Roll) using Perspective-n-Point (PnP).
    
    This class transforms 2D facial landmarks into 3D orientation by mapping 
    detected image points to a canonical 3D human face model.
    """

    def __init__(self, image_size: Tuple[int, int]):
        """
        Args:
            image_size: (width, height) of the camera frame in pixels.
        """
        self.width, self.height = image_size
        
        # 1. Camera Intrinsics (Approximated)
        # Using a simple pinhole camera model where focal length equals image width.
        self.camera_matrix = self._build_camera_matrix(image_size)
        
        # Assuming no lens distortion (standard for generic webcam apps)
        self.dist_coeffs = np.zeros((4, 1))

        # 2. Canonical 3D Face Model
        # These points represent a generic human face in a 3D coordinate system.
        # Unit: Millimeters. Origin (0,0,0) is roughly the center of the head.
        self.model_points = np.array([
            (0.0, 0.0, 0.0),            # 1: Nose tip
            (0.0, -63.6, -12.5),       # 152: Chin
            (-43.3, 32.7, -26.0),    # 33: Left eye left corner
            (43.3, 32.7, -26.0),     # 263: Right eye right corner
            (-28.9, -28.9, -24.1),   # 61: Left mouth corner
            (28.9, -28.9, -24.1)     # 291: Right mouth corner
        ], dtype=np.float32)

        # 3. MediaPipe Landmark Mapping
        # Mapping canonical indices to MediaPipe's 468-point mesh
        self.landmark_indices = {
            "nose": 1,
            "chin": 152,
            "left_eye": 33,
            "right_eye": 263,
            "left_mouth": 61,
            "right_mouth": 291
        }

    def estimate(self, landmarks_2d: np.ndarray) -> Dict[str, float]:
        """
        Calculates the rotation of the head relative to the camera.

        Args:
            landmarks_2d: (N, 2) or (N, 3) array of landmarks in pixel coordinates.

        Returns:
            Dict: {'yaw': deg, 'pitch': deg, 'roll': deg}
        """
        # Extract the specific points needed for PnP
        image_points = np.array([
            landmarks_2d[self.landmark_indices["nose"]],
            landmarks_2d[self.landmark_indices["chin"]],
            landmarks_2d[self.landmark_indices["left_eye"]],
            landmarks_2d[self.landmark_indices["right_eye"]],
            landmarks_2d[self.landmark_indices["left_mouth"]],
            landmarks_2d[self.landmark_indices["right_mouth"]],
        ], dtype=np.float32)
        
        # Solve PnP: Finds the Rotation (rvec) and Translation (tvec) 
        # that projects 3D model points onto 2D image points.
        success, rvec, tvec = cv2.solvePnP(
            self.model_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        return self._rotation_vector_to_euler_angles(rvec)

    def _build_camera_matrix(self, image_size: Tuple[int, int]) -> np.ndarray:
        """Constructs the intrinsic camera matrix K."""
        focal_length = self.width
        center = (self.width / 2, self.height / 2)

        return np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

    def _rotation_vector_to_euler_angles(self, rvec: np.ndarray) -> Dict[str, float]:
        """
        Converts a Rodrigues Rotation Vector to Euler Angles (Degrees).
        Uses a projection matrix decomposition for better stability.
        """
        # Convert rotation vector to a 3x3 Rotation Matrix
        rmat, _ = cv2.Rodrigues(rvec)
        
        # Create a 3x4 projection matrix [R | T] (T is ignored here)
        projection_matrix = np.hstack((rmat, np.zeros((3, 1))))
        
        # Decompose projection matrix into Euler angles
        # Returns angles in degrees for degrees-of-freedom: (pitch, yaw, roll)
        # Note: cv2.decomposeProjectionMatrix is often more stable than manual atan2
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)

        pitch, yaw, roll = euler_angles.flatten()

        # Adjust angles to match standard head pose convention:
        # Pitch: + is looking down, - is looking up
        # Yaw: + is looking right, - is looking left
        # Roll: + is tilting head right, - is tilting head left
        return {
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll
        }