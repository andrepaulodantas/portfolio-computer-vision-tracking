"""SORT-style multi-object tracker with persistent IDs and trajectory trails."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.vision.association import associate_detections_to_tracks
from app.vision.geometry import centroid, iou
from app.vision.kalman import KalmanBoxFilter, state_to_bbox


@dataclass
class Detection:
    """Detector observation consumed by the tracker."""

    bbox: np.ndarray
    confidence: float
    class_name: str


@dataclass
class Track:
    """Internal track managed by the Kalman / Hungarian tracker."""

    track_id: int
    kf: KalmanBoxFilter
    class_name: str
    confidence: float
    hits: int = 1
    hit_streak: int = 1
    age: int = 1
    time_since_update: int = 0
    dwell_frames: int = 1
    trail: list[tuple[float, float]] = field(default_factory=list)
    bbox: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    confirmed: bool = False


class MultiObjectTracker:
    """Online multi-object tracker using Kalman prediction and IoU association."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 12,
        min_hits: int = 2,
        trail_length: int = 28,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.trail_length = trail_length
        self.tracks: list[Track] = []
        self._next_id = 1
        self.frame_index = 0
        self.id_switches = 0
        self._gt_to_track: dict[int, int] = {}

    def reset(self) -> None:
        """Clear all tracks and identity bookkeeping."""
        self.tracks.clear()
        self._next_id = 1
        self.frame_index = 0
        self.id_switches = 0
        self._gt_to_track.clear()

    def update(
        self,
        detections: list[Detection],
        ground_truth_ids: list[int] | None = None,
        ground_truth_boxes: list[np.ndarray] | None = None,
    ) -> list[Track]:
        """Predict, associate, update, birth, and retire tracks for one frame."""
        self.frame_index += 1
        predicted_boxes: list[np.ndarray] = []
        surviving: list[Track] = []

        for track in self.tracks:
            predicted = track.kf.predict()
            track.age += 1
            track.time_since_update += 1
            if track.time_since_update > 1:
                track.hit_streak = 0
            if np.all(np.isfinite(predicted)):
                track.bbox = predicted
                predicted_boxes.append(predicted)
                surviving.append(track)

        self.tracks = surviving
        det_boxes = (
            np.stack([det.bbox for det in detections], axis=0)
            if detections
            else np.empty((0, 4), dtype=np.float32)
        )
        trk_boxes = (
            np.stack(predicted_boxes, axis=0)
            if predicted_boxes
            else np.empty((0, 4), dtype=np.float32)
        )

        matches, unmatched_dets, _unmatched_trks = associate_detections_to_tracks(
            det_boxes, trk_boxes, self.iou_threshold
        )

        for det_i, trk_i in matches:
            detection = detections[int(det_i)]
            track = self.tracks[int(trk_i)]
            track.bbox = track.kf.update(detection.bbox)
            track.confidence = detection.confidence
            track.class_name = detection.class_name
            track.hits += 1
            track.hit_streak += 1
            track.time_since_update = 0
            track.dwell_frames += 1
            if track.hits >= self.min_hits:
                track.confirmed = True
            self._append_trail(track)

        for det_i in unmatched_dets:
            self._birth_track(detections[int(det_i)])

        alive: list[Track] = []
        for track in self.tracks:
            if track.time_since_update <= self.max_age:
                if track.time_since_update > 0:
                    track.bbox = state_to_bbox(track.kf.x)
                    self._append_trail(track)
                alive.append(track)
        self.tracks = alive

        if ground_truth_ids is not None and ground_truth_boxes is not None:
            self._update_id_switches(ground_truth_ids, ground_truth_boxes)

        return [track for track in self.tracks if self._is_visible(track)]

    def _birth_track(self, detection: Detection) -> None:
        track = Track(
            track_id=self._next_id,
            kf=KalmanBoxFilter(detection.bbox),
            class_name=detection.class_name,
            confidence=detection.confidence,
            bbox=detection.bbox.astype(np.float32).copy(),
            confirmed=self.min_hits <= 1,
        )
        self._next_id += 1
        self._append_trail(track)
        self.tracks.append(track)

    def _append_trail(self, track: Track) -> None:
        cx, cy = centroid(track.bbox)
        track.trail.append((cx, cy))
        if len(track.trail) > self.trail_length:
            track.trail = track.trail[-self.trail_length :]

    def _is_visible(self, track: Track) -> bool:
        if track.time_since_update > 0:
            return False
        if track.confirmed:
            return True
        return self.frame_index <= self.min_hits or track.hit_streak >= self.min_hits

    def _update_id_switches(
        self,
        ground_truth_ids: list[int],
        ground_truth_boxes: list[np.ndarray],
    ) -> None:
        """Count identity switches by matching visible tracks to ground-truth actors."""
        visible = [track for track in self.tracks if self._is_visible(track)]
        assigned_tracks: set[int] = set()
        for gt_id, gt_box in zip(ground_truth_ids, ground_truth_boxes, strict=False):
            best_iou = 0.0
            best_track: Track | None = None
            for track in visible:
                if track.track_id in assigned_tracks:
                    continue
                score = iou(track.bbox, gt_box)
                if score > best_iou:
                    best_iou = score
                    best_track = track
            if best_track is None or best_iou < 0.3:
                continue
            assigned_tracks.add(best_track.track_id)
            previous = self._gt_to_track.get(gt_id)
            if previous is not None and previous != best_track.track_id:
                self.id_switches += 1
            self._gt_to_track[gt_id] = best_track.track_id
