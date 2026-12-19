"""Kalman filter unit tests."""

import numpy as np

from app.vision.kalman import KalmanBoxFilter, bbox_to_measurement, state_to_bbox


def test_measurement_roundtrip() -> None:
    box = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
    measurement = bbox_to_measurement(box)
    state = np.zeros((7, 1), dtype=np.float32)
    state[:4] = measurement
    recovered = state_to_bbox(state)
    np.testing.assert_allclose(recovered, box, atol=1e-3)


def test_kalman_tracks_constant_velocity() -> None:
    box = np.array([100.0, 80.0, 160.0, 130.0], dtype=np.float32)
    kf = KalmanBoxFilter(box)
    for step in range(1, 8):
        kf.predict()
        moved = box + np.array([4.0 * step, 2.0 * step, 4.0 * step, 2.0 * step], dtype=np.float32)
        updated = kf.update(moved)
    vx, vy = kf.velocity
    assert vx > 1.5
    assert vy > 0.5
    assert updated[0] > box[0]
