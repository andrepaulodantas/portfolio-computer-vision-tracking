"""IoU association with Hungarian assignment for detection-to-track matching."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.vision.geometry import iou_matrix


def associate_detections_to_tracks(
    detections: np.ndarray,
    tracks: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match detections to predicted tracks using IoU and the Hungarian algorithm.

    Returns:
        matches: array of shape (K, 2) with [detection_index, track_index]
        unmatched_detections: 1D array of detection indices
        unmatched_tracks: 1D array of track indices
    """
    if len(tracks) == 0:
        unmatched_dets = np.arange(len(detections), dtype=np.int32)
        return (
            np.empty((0, 2), dtype=np.int32),
            unmatched_dets,
            np.empty((0,), dtype=np.int32),
        )
    if len(detections) == 0:
        unmatched_trks = np.arange(len(tracks), dtype=np.int32)
        return (
            np.empty((0, 2), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            unmatched_trks,
        )

    overlaps = iou_matrix(detections, tracks)
    cost = 1.0 - overlaps
    row_idx, col_idx = linear_sum_assignment(cost)

    matches: list[list[int]] = []
    unmatched_detections = set(range(len(detections)))
    unmatched_tracks = set(range(len(tracks)))

    for det_i, trk_i in zip(row_idx, col_idx, strict=True):
        if overlaps[det_i, trk_i] < iou_threshold:
            continue
        matches.append([int(det_i), int(trk_i)])
        unmatched_detections.discard(int(det_i))
        unmatched_tracks.discard(int(trk_i))

    match_array = (
        np.array(matches, dtype=np.int32) if matches else np.empty((0, 2), dtype=np.int32)
    )
    return (
        match_array,
        np.array(sorted(unmatched_detections), dtype=np.int32),
        np.array(sorted(unmatched_tracks), dtype=np.int32),
    )
