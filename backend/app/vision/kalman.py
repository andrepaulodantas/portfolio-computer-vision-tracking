"""Constant-velocity Kalman filter for bounding-box tracking."""

from __future__ import annotations

import numpy as np


def bbox_to_measurement(bbox: np.ndarray) -> np.ndarray:
    """Convert an xyxy box into [cx, cy, area, aspect] measurement space."""
    width = max(1e-3, float(bbox[2] - bbox[0]))
    height = max(1e-3, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + width / 2.0
    cy = float(bbox[1]) + height / 2.0
    area = width * height
    aspect = width / height
    return np.array([[cx], [cy], [area], [aspect]], dtype=np.float32)


def state_to_bbox(state: np.ndarray) -> np.ndarray:
    """Convert a Kalman state vector back into an xyxy box."""
    cx = float(state[0, 0])
    cy = float(state[1, 0])
    area = max(1e-3, float(state[2, 0]))
    aspect = max(1e-3, float(state[3, 0]))
    width = np.sqrt(area * aspect)
    height = area / max(width, 1e-3)
    return np.array(
        [cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0],
        dtype=np.float32,
    )


class KalmanBoxFilter:
    """Seven-dimensional Kalman filter used by the multi-object tracker.

    State layout: [cx, cy, area, aspect, vx, vy, va].
    """

    def __init__(self, bbox: np.ndarray) -> None:
        self.dim_x = 7
        self.dim_z = 4
        self.x = np.zeros((self.dim_x, 1), dtype=np.float32)
        self.P = np.eye(self.dim_x, dtype=np.float32) * 10.0
        self.F = np.eye(self.dim_x, dtype=np.float32)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0
        self.H = np.zeros((self.dim_z, self.dim_x), dtype=np.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0
        self.R = np.eye(self.dim_z, dtype=np.float32)
        self.R[2:, 2:] *= 10.0
        self.Q = np.eye(self.dim_x, dtype=np.float32)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0
        measurement = bbox_to_measurement(bbox)
        self.x[:4] = measurement

    def predict(self) -> np.ndarray:
        """Advance the state one frame and return the predicted box."""
        if self.x[2, 0] + self.x[6, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return state_to_bbox(self.x)

    def update(self, bbox: np.ndarray) -> np.ndarray:
        """Correct the filter with a matched detection and return the updated box."""
        z = bbox_to_measurement(bbox)
        y = z - self.H @ self.x
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        identity = np.eye(self.dim_x, dtype=np.float32)
        self.P = (identity - k @ self.H) @ self.P
        return state_to_bbox(self.x)

    @property
    def velocity(self) -> tuple[float, float]:
        """Return the estimated center velocity in pixels per frame."""
        return float(self.x[4, 0]), float(self.x[5, 0])
