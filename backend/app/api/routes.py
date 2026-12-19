"""FastAPI routes for sequences, sessions, frames, and uploads."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from app.config import settings
from app.models.schemas import (
    HealthResponse,
    SeekRequest,
    SequenceSummary,
    SessionAnalytics,
    SessionCreateRequest,
    SessionState,
    TrackerConfig,
)
from app.vision.pipeline import decode_image_bytes, manager

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service liveness information."""
    return HealthResponse(status="ok", service=settings.app_name, version="1.0.0")


@router.get("/sequences", response_model=list[SequenceSummary])
def list_sequences() -> list[SequenceSummary]:
    """List built-in and uploaded sequences."""
    return manager.list_sequences()


@router.get("/sequences/{sequence_id}", response_model=SequenceSummary)
def get_sequence(sequence_id: str) -> SequenceSummary:
    """Return metadata for a single sequence."""
    for item in manager.list_sequences():
        if item.sequence_id == sequence_id:
            return item
    raise HTTPException(status_code=404, detail="Sequence not found")


@router.post("/sessions", response_model=SessionState)
def create_session(payload: SessionCreateRequest) -> SessionState:
    """Open a tracking session on a known sequence."""
    try:
        session = manager.create_session(payload.sequence_id, payload.config)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Sequence not found") from exc
    return session.state()


@router.get("/sessions/{session_id}", response_model=SessionState)
def get_session(session_id: str) -> SessionState:
    """Return the current session state."""
    return _session(session_id).state()


@router.post("/sessions/{session_id}/step", response_model=SessionState)
def step_session(session_id: str, delta: int = 1) -> SessionState:
    """Advance or rewind the playhead by a frame delta."""
    session = _session(session_id)
    session.step(delta)
    return session.state()


@router.post("/sessions/{session_id}/seek", response_model=SessionState)
def seek_session(session_id: str, payload: SeekRequest) -> SessionState:
    """Jump to an absolute frame index."""
    session = _session(session_id)
    if payload.frame_index >= session.frame_count:
        raise HTTPException(status_code=400, detail="Frame index out of range")
    session.seek(payload.frame_index)
    return session.state()


@router.post("/sessions/{session_id}/reset", response_model=SessionState)
def reset_session(session_id: str) -> SessionState:
    """Reset the tracker and return to the first frame."""
    session = _session(session_id)
    session.frame_index = 0
    session.recompute()
    return session.state()


@router.patch("/sessions/{session_id}/config", response_model=SessionState)
def update_config(session_id: str, payload: TrackerConfig) -> SessionState:
    """Apply live confidence, IoU, and overlay settings."""
    session = _session(session_id)
    session.apply_config(payload)
    return session.state()


@router.get("/sessions/{session_id}/frame")
def current_frame(session_id: str, annotated: bool = True) -> Response:
    """Return the current raw or annotated JPEG frame."""
    session = _session(session_id)
    record = session.current()
    if annotated:
        payload = record.annotated_jpeg
    else:
        from app.vision.renderer import encode_jpeg

        payload = encode_jpeg(record.raw, settings.jpeg_quality)
    return Response(content=payload, media_type="image/jpeg")


@router.get("/sessions/{session_id}/frame/{frame_index}")
def frame_at(session_id: str, frame_index: int, annotated: bool = True) -> Response:
    """Return a JPEG for a specific frame index."""
    session = _session(session_id)
    if frame_index < 0 or frame_index >= session.frame_count:
        raise HTTPException(status_code=400, detail="Frame index out of range")
    record = session.ensure_frame(frame_index)
    if annotated:
        payload = record.annotated_jpeg
    else:
        from app.vision.renderer import encode_jpeg

        payload = encode_jpeg(record.raw, settings.jpeg_quality)
    return Response(content=payload, media_type="image/jpeg")


@router.get("/sessions/{session_id}/telemetry")
def session_telemetry(session_id: str) -> dict:
    """Return current-frame telemetry."""
    return _session(session_id).current().telemetry.model_dump()


@router.get("/sessions/{session_id}/analytics", response_model=SessionAnalytics)
def session_analytics(session_id: str) -> SessionAnalytics:
    """Return aggregated track and scene analytics."""
    session = _session(session_id)
    session.current()
    return session.analytics()


@router.post("/uploads", response_model=SequenceSummary)
async def upload_frames(files: list[UploadFile] = File(...)) -> SequenceSummary:
    """Create an upload sequence from one or more image frames."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one image is required")
    if len(files) > settings.max_upload_frames:
        raise HTTPException(status_code=400, detail="Too many frames")
    frames = []
    total = 0
    for upload in files:
        payload = await upload.read()
        total += len(payload)
        if total > settings.max_upload_bytes:
            raise HTTPException(status_code=400, detail="Upload exceeds size limit")
        try:
            frames.append(decode_image_bytes(payload))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    sequence_id = manager.register_upload(frames)
    height, width = frames[0].shape[:2]
    return SequenceSummary(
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


def _session(session_id: str):
    try:
        return manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
