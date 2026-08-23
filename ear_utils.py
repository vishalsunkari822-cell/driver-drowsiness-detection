"""
ear_utils.py
------------
Eye Aspect Ratio (EAR) math.

EAR formula (Soukupova & Cech, 2016):
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

Where p1..p6 are 6 points around the eye, ordered:
p1 = left corner, p4 = right corner, p2,p3 = top lid, p5,p6 = bottom lid.

When the eye is open, the vertical distances (numerator) are large
relative to the horizontal distance (denominator) -> EAR is higher (~0.25-0.35).
When the eye closes, the vertical distances shrink -> EAR drops toward 0.
"""

import numpy as np


def _euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks_px, eye_idx):
    """
    landmarks_px: list of (x, y) pixel coordinates for ALL face landmarks
    eye_idx: list of 6 indices into landmarks_px for one eye,
             ordered [left_corner, top1, top2, right_corner, bottom1, bottom2]
    """
    p1 = landmarks_px[eye_idx[0]]
    p2 = landmarks_px[eye_idx[1]]
    p3 = landmarks_px[eye_idx[2]]
    p4 = landmarks_px[eye_idx[3]]
    p5 = landmarks_px[eye_idx[4]]
    p6 = landmarks_px[eye_idx[5]]

    vertical_1 = _euclidean(p2, p6)
    vertical_2 = _euclidean(p3, p5)
    horizontal = _euclidean(p1, p4)

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def landmarks_to_pixel_coords(face_landmarks, frame_width, frame_height):
    """Convert MediaPipe's normalized (0-1) landmarks to pixel (x, y) tuples."""
    return [
        (int(lm.x * frame_width), int(lm.y * frame_height))
        for lm in face_landmarks.landmark
    ]