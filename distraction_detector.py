"""
distraction_detector.py
-------------------------
Feature B: Distraction Detection

Uses classic OpenCV head-pose estimation: match a small set of 2D
face landmarks (from MediaPipe) against a generic 3D face model,
solve for rotation with cv2.solvePnP, and convert that into
yaw (left/right) and pitch (up/down) angles in degrees.

If the driver's head stays turned away for more than a few seconds,
we flag a distraction event.
"""

import time
import numpy as np
import cv2
import config

# Generic 3D face model points (in an arbitrary unit, roughly mm).
# Order MUST match config.HEAD_POSE_IDX order below.
_MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, -330.0, -65.0),     # chin
    (-225.0, 170.0, -135.0),  # left eye corner
    (225.0, 170.0, -135.0),   # right eye corner
    (-150.0, -150.0, -125.0), # left mouth corner
    (150.0, -150.0, -125.0),  # right mouth corner
], dtype=np.float64)

_LANDMARK_ORDER = ["nose_tip", "chin", "left_eye_corner",
                    "right_eye_corner", "left_mouth_corner", "right_mouth_corner"]


def _rotation_matrix_to_euler_angles(R):
    """Convert a 3x3 rotation matrix to pitch/yaw/roll in degrees."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0
        roll = np.arctan2(-R[1, 2], R[1, 1])

    return np.degrees(pitch), np.degrees(yaw), np.degrees(roll)


class DistractionDetector:
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Approximate camera intrinsics (good enough for angle estimation,
        # doesn't need real calibration for a hackathon demo)
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)
        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros((4, 1))  # assume no lens distortion

        self.looking_away = False
        self.look_away_start_time = None
        self.is_distracted = False  # true once threshold time is exceeded
        self.distraction_events = 0

    def update(self, landmarks_px):
        """
        landmarks_px: full list of (x, y) pixel points from MediaPipe (468 pts)
        Returns a status dict.
        """
        idx = config.HEAD_POSE_IDX
        image_points = np.array([
            landmarks_px[idx[name]] for name in _LANDMARK_ORDER
        ], dtype=np.float64)

        success, rotation_vec, _ = cv2.solvePnP(
            _MODEL_POINTS_3D, image_points, self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return {"yaw": 0, "pitch": 0, "direction": "UNKNOWN", "is_distracted": False}

        rotation_matrix, _ = cv2.Rodrigues(rotation_vec)
        pitch, yaw, roll = _rotation_matrix_to_euler_angles(rotation_matrix)

        turned_away = (
            abs(yaw) > config.YAW_THRESHOLD_DEG
            or abs(pitch) > config.PITCH_THRESHOLD_DEG
        )

        now = time.time()
        if turned_away:
            if not self.looking_away:
                self.looking_away = True
                self.look_away_start_time = now
            elapsed = now - self.look_away_start_time
            if elapsed >= config.DISTRACTION_ALERT_SECONDS and not self.is_distracted:
                self.is_distracted = True
                self.distraction_events += 1
        else:
            self.looking_away = False
            self.look_away_start_time = None
            self.is_distracted = False

        direction = self._direction_label(yaw, pitch)

        return {
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "direction": direction,
            "is_distracted": self.is_distracted,
            "distraction_events": self.distraction_events,
        }

    @staticmethod
    def _direction_label(yaw, pitch):
        if abs(yaw) <= config.YAW_THRESHOLD_DEG and abs(pitch) <= config.PITCH_THRESHOLD_DEG:
            return "FORWARD"
        if abs(yaw) > abs(pitch):
            return "LEFT" if yaw > 0 else "RIGHT"
        return "UP" if pitch > 0 else "DOWN"

    def reset_session(self):
        fw, fh = self.frame_width, self.frame_height
        self.__init__(fw, fh)