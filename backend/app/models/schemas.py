"""Request and response schemas for the TrackSight API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Point(BaseModel):
    """Normalized or pixel-space 2D point."""

    x: float
    y: float


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


class ZoneDefinition(BaseModel):
    """Region of interest used for intrusion or line-crossing analytics."""

    zone_id: str
    name: str
    kind: Literal["intrusion", "counting_line"]
    points: list[Point]
    color: str = "#f59e0b"


class SequenceSummary(BaseModel):
    """Catalog entry for a built-in or uploaded multi-frame sequence."""

    sequence_id: str
    name: str
    description: str
    frame_count: int
    width: int
    height: int
    fps: float
    source: Literal["synthetic", "upload"]
    default_zones: list[ZoneDefinition]


class TrackerConfig(BaseModel):
    """Live tracker hyperparameters exposed to the studio UI."""

    confidence_threshold: float = Field(default=0.45, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.30, ge=0.05, le=0.90)
    max_age: int = Field(default=12, ge=1, le=60)
    min_hits: int = Field(default=2, ge=1, le=10)
    show_trails: bool = True
    show_zones: bool = True
    show_labels: bool = True
    zones: list[ZoneDefinition] | None = None


class DetectionOut(BaseModel):
    """Single detector output for a frame."""

    bbox: BoundingBox
    confidence: float
    class_name: str


class TrackOut(BaseModel):
    """Confirmed track state for a single frame."""

    track_id: int
    bbox: BoundingBox
    class_name: str
    confidence: float
    age: int
    hits: int
    dwell_frames: int
    dwell_seconds: float
    speed_px: float
    velocity: Point
    trail: list[Point]
    in_zone_ids: list[str]


class ZoneEvent(BaseModel):
    """Zone intrusion or counting-line crossing recorded on a frame."""

    zone_id: str
    zone_name: str
    kind: Literal["intrusion", "counting_line"]
    track_id: int
    class_name: str
    frame_index: int


class FrameTelemetry(BaseModel):
    """Per-frame performance and scene statistics."""

    frame_index: int
    detection_count: int
    track_count: int
    mean_confidence: float
    inference_ms: float
    tracking_ms: float
    render_ms: float
    fps: float
    id_switches: int
    intrusion_count: int
    line_crossings: int
    class_distribution: dict[str, int]


class TrackAnalytics(BaseModel):
    """Aggregated analytics for one persistent track."""

    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    dwell_frames: int
    dwell_seconds: float
    mean_speed_px: float
    max_speed_px: float
    mean_confidence: float
    path_length_px: float
    last_velocity: Point
    zone_visits: list[str]


class SessionAnalytics(BaseModel):
    """Session-level analytics covering tracks, classes, and telemetry history."""

    session_id: str
    sequence_id: str
    frame_index: int
    frame_count: int
    unique_tracks: int
    active_tracks: int
    id_switches: int
    total_intrusions: int
    total_line_crossings: int
    mean_fps: float
    mean_confidence: float
    class_distribution: dict[str, int]
    fps_history: list[float]
    confidence_history: list[float]
    tracks: list[TrackAnalytics]
    recent_events: list[ZoneEvent]


class SessionState(BaseModel):
    """Current playback and tracker state for a studio session."""

    session_id: str
    sequence_id: str
    frame_index: int
    frame_count: int
    width: int
    height: int
    fps: float
    playing: bool
    config: TrackerConfig
    telemetry: FrameTelemetry
    tracks: list[TrackOut]
    detections: list[DetectionOut]
    events: list[ZoneEvent]


class SessionCreateRequest(BaseModel):
    """Payload used to open a tracking session on a known sequence."""

    sequence_id: str
    config: TrackerConfig | None = None


class SeekRequest(BaseModel):
    """Jump the session playhead to a specific frame index."""

    frame_index: int = Field(ge=0)


class HealthResponse(BaseModel):
    """Liveness payload for orchestration and the studio status badge."""

    status: str
    service: str
    version: str
