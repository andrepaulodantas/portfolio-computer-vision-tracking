"""IoU and Hungarian association tests."""

import numpy as np

from app.vision.association import associate_detections_to_tracks
from app.vision.geometry import iou, point_in_polygon, segments_intersect


def test_iou_identical_boxes() -> None:
    box = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    assert iou(box, box) == 1.0


def test_iou_disjoint_boxes() -> None:
    a = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    b = np.array([20.0, 20.0, 30.0, 30.0], dtype=np.float32)
    assert iou(a, b) == 0.0


def test_hungarian_matches_overlapping_pairs() -> None:
    detections = np.array(
        [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 70.0, 70.0]],
        dtype=np.float32,
    )
    tracks = np.array(
        [[1.0, 1.0, 11.0, 11.0], [48.0, 49.0, 69.0, 71.0]],
        dtype=np.float32,
    )
    matches, unmatched_dets, unmatched_trks = associate_detections_to_tracks(
        detections, tracks, iou_threshold=0.3
    )
    assert len(matches) == 2
    assert len(unmatched_dets) == 0
    assert len(unmatched_trks) == 0


def test_point_in_polygon_and_line_crossing() -> None:
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_polygon(5.0, 5.0, square)
    assert not point_in_polygon(15.0, 5.0, square)
    assert segments_intersect((0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0))
    assert not segments_intersect((0.0, 0.0), (1.0, 0.0), (0.0, 2.0), (1.0, 2.0))
