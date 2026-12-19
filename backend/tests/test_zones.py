"""Zone intrusion and counting-line tests."""

import numpy as np

from app.models.schemas import ZoneDefinition
from app.vision.kalman import KalmanBoxFilter
from app.vision.tracker import Track
from app.vision.zones import ZoneMonitor, default_point


def _track(track_id: int, x: float, y: float) -> Track:
    box = np.array([x, y, x + 20.0, y + 20.0], dtype=np.float32)
    return Track(
        track_id=track_id,
        kf=KalmanBoxFilter(box),
        class_name="pedestrian",
        confidence=0.9,
        bbox=box,
        confirmed=True,
    )


def test_intrusion_event_fires_once() -> None:
    zone = ZoneDefinition(
        zone_id="roi",
        name="Restricted",
        kind="intrusion",
        points=[
            default_point(0, 0),
            default_point(100, 0),
            default_point(100, 100),
            default_point(0, 100),
        ],
    )
    monitor = ZoneMonitor(zones=[zone])
    events, occupancy = monitor.evaluate([_track(1, 20, 20)], frame_index=0)
    assert occupancy[1] == ["roi"]
    assert len(events) == 1
    events_again, _ = monitor.evaluate([_track(1, 24, 22)], frame_index=1)
    assert events_again == []
    assert monitor.total_intrusions == 1


def test_counting_line_detects_crossing() -> None:
    zone = ZoneDefinition(
        zone_id="line",
        name="Counter",
        kind="counting_line",
        points=[default_point(50, 0), default_point(50, 100)],
    )
    monitor = ZoneMonitor(zones=[zone])
    monitor.evaluate([_track(7, 20, 40)], frame_index=0)
    events, _ = monitor.evaluate([_track(7, 60, 40)], frame_index=1)
    assert len(events) == 1
    assert events[0].kind == "counting_line"
    assert monitor.total_line_crossings == 1
