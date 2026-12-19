"""Session orchestration for detection, tracking, analytics, and rendering."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.config import settings
from app.models.schemas import (
    BoundingBox,
    DetectionOut,
    FrameTelemetry,
    Point,
    SequenceSummary,
    SessionAnalytics,
    SessionState,
    TrackAnalytics,
    TrackerConfig,
    TrackOut,
    ZoneDefinition,
    ZoneEvent,
)
from app.vision.detector import SyntheticSceneDetector, UploadFrameDetector
from app.vision.geometry import centroid
from app.vision.renderer import encode_jpeg, render_annotated_frame
from app.vision.sequences import HEIGHT, WIDTH, SequenceLibrary
from app.vision.tracker import Detection, MultiObjectTracker, Track
from app.vision.zones import ZoneMonitor


def _bbox_model(box: np.ndarray) -> BoundingBox:
    return BoundingBox(x1=float(box[0]), y1=float(box[1]), x2=float(box[2]), y2=float(box[3]))


@dataclass
class FrameRecord:
    """Cached outputs for one processed frame."""

    raw: np.ndarray
    annotated_jpeg: bytes
    detections: list[Detection]
    tracks: list[TrackOut]
    telemetry: FrameTelemetry
    events: list[ZoneEvent]


@dataclass
class TrackHistory:
    """Running analytics for a persistent identity."""

    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    confidences: list[float] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    path_length_px: float = 0.0
    last_centroid: tuple[float, float] | None = None
    last_velocity: tuple[float, float] = (0.0, 0.0)
    zone_visits: set[str] = field(default_factory=set)


class TrackingSession:
    """Stateful tracking session bound to a synthetic or uploaded sequence."""

    def __init__(
        self,
        sequence_id: str,
        frames: list[np.ndarray] | None,
        library: SequenceLibrary | None,
        config: TrackerConfig,
        fps: float,
        source: str,
        zones: list[ZoneDefinition],
    ) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.sequence_id = sequence_id
        self.frames = frames
        self.library = library
        self.config = config
        self.fps = fps
        self.source = source
        self.frame_index = 0
        self.playing = False
        self.records: dict[int, FrameRecord] = {}
        self.history: dict[int, TrackHistory] = {}
        self.events: list[ZoneEvent] = []
        self.fps_history: list[float] = []
        self.confidence_history: list[float] = []
        self.synthetic_detector = SyntheticSceneDetector()
        self.upload_detector = UploadFrameDetector()
        active_zones = config.zones if config.zones is not None else zones
        self.zones = active_zones
        self.tracker = MultiObjectTracker(
            iou_threshold=config.iou_threshold,
            max_age=config.max_age,
            min_hits=config.min_hits,
        )
        self.zone_monitor = ZoneMonitor(zones=list(active_zones))
        self.width = frames[0].shape[1] if frames else WIDTH
        self.height = frames[0].shape[0] if frames else HEIGHT
        self.frame_count = len(frames) if frames is not None else library.get_spec(sequence_id).frame_count  # type: ignore[union-attr]

    def raw_frame(self, index: int) -> np.ndarray:
        if self.frames is not None:
            return self.frames[index]
        assert self.library is not None
        return self.library.render_frame(self.sequence_id, index)

    def ground_truth(self, index: int) -> tuple[list[int] | None, list[np.ndarray] | None]:
        if self.library is None or self.source != "synthetic":
            return None, None
        ids, boxes, _classes = self.library.ground_truth(self.sequence_id, index)
        return ids, boxes

    def apply_config(self, config: TrackerConfig) -> None:
        """Replace tracker settings and recompute the sequence from the origin."""
        self.config = config
        if config.zones is not None:
            self.zones = config.zones
        self.recompute()

    def recompute(self) -> None:
        """Reset temporal state and process every frame up to the current playhead."""
        target = self.frame_index
        self.records.clear()
        self.history.clear()
        self.events.clear()
        self.fps_history.clear()
        self.confidence_history.clear()
        self.tracker = MultiObjectTracker(
            iou_threshold=self.config.iou_threshold,
            max_age=self.config.max_age,
            min_hits=self.config.min_hits,
        )
        self.zone_monitor = ZoneMonitor(zones=list(self.zones))
        self.upload_detector.reset()
        self.frame_index = 0
        for index in range(target + 1):
            self._process_frame(index)
        self.frame_index = target

    def ensure_frame(self, index: int) -> FrameRecord:
        """Process frames sequentially until the requested index is available."""
        index = int(np.clip(index, 0, self.frame_count - 1))
        if index in self.records and index <= max(self.records):
            # Sequential cache is valid only when earlier frames were processed with the same config.
            if all(i in self.records for i in range(index + 1)):
                self.frame_index = index
                return self.records[index]
        start = 0 if not self.records else max(self.records) + 1
        if start > index:
            self.recompute_to(index)
            return self.records[index]
        for frame_i in range(start, index + 1):
            self._process_frame(frame_i)
        self.frame_index = index
        return self.records[index]

    def recompute_to(self, index: int) -> None:
        self.frame_index = index
        self.recompute()

    def step(self, delta: int = 1) -> FrameRecord:
        next_index = int(np.clip(self.frame_index + delta, 0, self.frame_count - 1))
        return self.ensure_frame(next_index)

    def seek(self, index: int) -> FrameRecord:
        return self.ensure_frame(index)

    def current(self) -> FrameRecord:
        return self.ensure_frame(self.frame_index)

    def _process_frame(self, index: int) -> FrameRecord:
        raw = self.raw_frame(index)
        t0 = time.perf_counter()
        if self.source == "synthetic":
            detections = self.synthetic_detector.detect(raw, self.config.confidence_threshold)
        else:
            detections = self.upload_detector.detect(raw, self.config.confidence_threshold)
        t1 = time.perf_counter()
        gt_ids, gt_boxes = self.ground_truth(index)
        tracks = self.tracker.update(detections, gt_ids, gt_boxes)
        t2 = time.perf_counter()
        events, occupancy = self.zone_monitor.evaluate(tracks, index)
        self.events.extend(events)
        track_models = [self._track_out(track, occupancy.get(track.track_id, [])) for track in tracks]
        self._update_history(index, tracks, occupancy)
        inference_ms = (t1 - t0) * 1000.0
        tracking_ms = (t2 - t1) * 1000.0
        mean_conf = (
            float(np.mean([det.confidence for det in detections])) if detections else 0.0
        )
        class_distribution: dict[str, int] = {}
        for track in tracks:
            class_distribution[track.class_name] = class_distribution.get(track.class_name, 0) + 1
        provisional = FrameTelemetry(
            frame_index=index,
            detection_count=len(detections),
            track_count=len(tracks),
            mean_confidence=mean_conf,
            inference_ms=inference_ms,
            tracking_ms=tracking_ms,
            render_ms=0.0,
            fps=0.0,
            id_switches=self.tracker.id_switches,
            intrusion_count=self.zone_monitor.total_intrusions,
            line_crossings=self.zone_monitor.total_line_crossings,
            class_distribution=class_distribution,
        )
        t3 = time.perf_counter()
        annotated = render_annotated_frame(
            raw, tracks, self.zones, occupancy, provisional, self.config
        )
        render_ms = (time.perf_counter() - t3) * 1000.0
        total_ms = inference_ms + tracking_ms + render_ms
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        telemetry = provisional.model_copy(update={"render_ms": render_ms, "fps": fps})
        # Redraw HUD with the final FPS figure.
        annotated = render_annotated_frame(
            raw, tracks, self.zones, occupancy, telemetry, self.config
        )
        record = FrameRecord(
            raw=raw,
            annotated_jpeg=encode_jpeg(annotated, settings.jpeg_quality),
            detections=detections,
            tracks=track_models,
            telemetry=telemetry,
            events=events,
        )
        self.records[index] = record
        self.fps_history.append(fps)
        self.confidence_history.append(mean_conf)
        return record

    def _track_out(self, track: Track, zone_ids: list[str]) -> TrackOut:
        vx, vy = track.kf.velocity
        speed = float(np.hypot(vx, vy))
        return TrackOut(
            track_id=track.track_id,
            bbox=_bbox_model(track.bbox),
            class_name=track.class_name,
            confidence=float(track.confidence),
            age=track.age,
            hits=track.hits,
            dwell_frames=track.dwell_frames,
            dwell_seconds=track.dwell_frames / max(self.fps, 1e-3),
            speed_px=speed,
            velocity=Point(x=vx, y=vy),
            trail=[Point(x=p[0], y=p[1]) for p in track.trail],
            in_zone_ids=zone_ids,
        )

    def _update_history(
        self,
        frame_index: int,
        tracks: list[Track],
        occupancy: dict[int, list[str]],
    ) -> None:
        for track in tracks:
            cx, cy = centroid(track.bbox)
            vx, vy = track.kf.velocity
            speed = float(np.hypot(vx, vy))
            history = self.history.get(track.track_id)
            if history is None:
                history = TrackHistory(
                    track_id=track.track_id,
                    class_name=track.class_name,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    last_centroid=(cx, cy),
                )
                self.history[track.track_id] = history
            else:
                if history.last_centroid is not None:
                    history.path_length_px += float(
                        np.hypot(cx - history.last_centroid[0], cy - history.last_centroid[1])
                    )
                history.last_centroid = (cx, cy)
                history.last_frame = frame_index
            history.class_name = track.class_name
            history.confidences.append(float(track.confidence))
            history.speeds.append(speed)
            history.last_velocity = (vx, vy)
            history.zone_visits.update(occupancy.get(track.track_id, []))

    def state(self) -> SessionState:
        record = self.current()
        return SessionState(
            session_id=self.session_id,
            sequence_id=self.sequence_id,
            frame_index=self.frame_index,
            frame_count=self.frame_count,
            width=self.width,
            height=self.height,
            fps=self.fps,
            playing=self.playing,
            config=self.config,
            telemetry=record.telemetry,
            tracks=record.tracks,
            detections=[
                DetectionOut(
                    bbox=_bbox_model(det.bbox),
                    confidence=det.confidence,
                    class_name=det.class_name,
                )
                for det in record.detections
            ],
            events=record.events,
        )

    def analytics(self) -> SessionAnalytics:
        record = self.current()
        tracks = []
        class_distribution: dict[str, int] = {}
        for history in self.history.values():
            class_distribution[history.class_name] = class_distribution.get(history.class_name, 0) + 1
            dwell_frames = history.last_frame - history.first_frame + 1
            tracks.append(
                TrackAnalytics(
                    track_id=history.track_id,
                    class_name=history.class_name,
                    first_frame=history.first_frame,
                    last_frame=history.last_frame,
                    dwell_frames=dwell_frames,
                    dwell_seconds=dwell_frames / max(self.fps, 1e-3),
                    mean_speed_px=float(np.mean(history.speeds)) if history.speeds else 0.0,
                    max_speed_px=float(np.max(history.speeds)) if history.speeds else 0.0,
                    mean_confidence=float(np.mean(history.confidences)) if history.confidences else 0.0,
                    path_length_px=history.path_length_px,
                    last_velocity=Point(x=history.last_velocity[0], y=history.last_velocity[1]),
                    zone_visits=sorted(history.zone_visits),
                )
            )
        tracks.sort(key=lambda item: item.track_id)
        return SessionAnalytics(
            session_id=self.session_id,
            sequence_id=self.sequence_id,
            frame_index=self.frame_index,
            frame_count=self.frame_count,
            unique_tracks=len(self.history),
            active_tracks=record.telemetry.track_count,
            id_switches=self.tracker.id_switches,
            total_intrusions=self.zone_monitor.total_intrusions,
            total_line_crossings=self.zone_monitor.total_line_crossings,
            mean_fps=float(np.mean(self.fps_history)) if self.fps_history else 0.0,
            mean_confidence=float(np.mean(self.confidence_history)) if self.confidence_history else 0.0,
            class_distribution=class_distribution,
            fps_history=self.fps_history[-120:],
            confidence_history=self.confidence_history[-120:],
            tracks=tracks,
            recent_events=self.events[-24:],
        )


class SessionManager:
    """In-memory registry of studio tracking sessions."""

    def __init__(self) -> None:
        self.library = SequenceLibrary()
        self.sessions: dict[str, TrackingSession] = {}
        self.uploads: dict[str, list[np.ndarray]] = {}

    def list_sequences(self) -> list[SequenceSummary]:
        catalog = self.library.list_sequences()
        for sequence_id, frames in self.uploads.items():
            height, width = frames[0].shape[:2]
            catalog.append(
                SequenceSummary(
                    sequence_id=sequence_id,
                    name=f"Upload {sequence_id[-4:]}",
                    description="User-supplied frame sequence processed with the generic detector.",
                    frame_count=len(frames),
                    width=width,
                    height=height,
                    fps=8.0,
                    source="upload",
                    default_zones=[],
                )
            )
        return catalog

    def create_session(self, sequence_id: str, config: TrackerConfig | None) -> TrackingSession:
        tracker_config = config or TrackerConfig(
            confidence_threshold=settings.default_confidence,
            iou_threshold=settings.default_iou,
            max_age=settings.default_max_age,
            min_hits=settings.default_min_hits,
        )
        if sequence_id in self.uploads:
            frames = self.uploads[sequence_id]
            session = TrackingSession(
                sequence_id=sequence_id,
                frames=frames,
                library=None,
                config=tracker_config,
                fps=8.0,
                source="upload",
                zones=tracker_config.zones or [],
            )
        else:
            spec = self.library.get_spec(sequence_id)
            session = TrackingSession(
                sequence_id=sequence_id,
                frames=None,
                library=self.library,
                config=tracker_config,
                fps=spec.fps,
                source="synthetic",
                zones=spec.zones,
            )
        session.ensure_frame(0)
        self.sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> TrackingSession:
        if session_id not in self.sessions:
            raise KeyError(session_id)
        return self.sessions[session_id]

    def register_upload(self, frames: list[np.ndarray]) -> str:
        sequence_id = f"upload-{uuid.uuid4().hex[:8]}"
        self.uploads[sequence_id] = frames
        return sequence_id


def decode_image_bytes(payload: bytes) -> np.ndarray:
    """Decode an uploaded image into a BGR frame."""
    array = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image")
    return frame


manager = SessionManager()
