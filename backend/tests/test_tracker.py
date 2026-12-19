"""Multi-object tracker identity tests."""

import numpy as np

from app.vision.tracker import Detection, MultiObjectTracker


def _box(x: float, y: float) -> np.ndarray:
    return np.array([x, y, x + 40.0, y + 30.0], dtype=np.float32)


def test_tracker_keeps_persistent_ids() -> None:
    tracker = MultiObjectTracker(iou_threshold=0.3, max_age=5, min_hits=1)
    ids_over_time: list[list[int]] = []
    for frame in range(8):
        detections = [
            Detection(_box(10 + frame * 5, 20), 0.9, "car"),
            Detection(_box(200 - frame * 4, 80), 0.88, "car"),
        ]
        tracks = tracker.update(detections)
        ids_over_time.append(sorted(track.track_id for track in tracks))
    assert ids_over_time[-1] == ids_over_time[1]
    assert len(ids_over_time[-1]) == 2
    assert tracker.id_switches == 0


def test_tracker_respects_confidence_filtered_input() -> None:
    tracker = MultiObjectTracker(min_hits=1)
    tracks = tracker.update([Detection(_box(12, 12), 0.95, "bus")])
    assert len(tracks) == 1
    assert tracks[0].class_name == "bus"
