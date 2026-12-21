"""Global camera motion between consecutive frames."""

from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    """Similarity transform (previous frame -> current frame) from sparse optical flow."""

    def __init__(self, width: int = 512) -> None:
        self.width = width
        self.previous: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> np.ndarray:
        """Return the 3x3 transform; NaN when the motion cannot be estimated (scene cut)."""
        scale = self.width / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        if previous is None:
            return np.eye(3)
        failed = np.full((3, 3), np.nan)
        points = cv2.goodFeaturesToTrack(previous, 300, 0.005, 10)
        if points is None or len(points) < 12:
            return failed
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(21, 21), maxLevel=3)
        ok = status.ravel() == 1
        if ok.sum() < 12:
            return failed
        matrix, inliers = cv2.estimateAffinePartial2D(points[ok], moved[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if matrix is None or inliers.sum() < max(10, 0.25 * ok.sum()):
            return failed
        matrix[:, 2] /= scale
        return np.vstack([matrix, [0, 0, 1]])


def warp_box(matrix: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Move a box with the camera: translate the centre, scale the size."""
    centre = matrix @ np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0])
    scale = float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))
    half = np.array([box[2] - box[0], box[3] - box[1]]) * scale / 2
    return np.concatenate([centre[:2] - half, centre[:2] + half])
