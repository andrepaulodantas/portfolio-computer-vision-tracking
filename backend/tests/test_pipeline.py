"""End-to-end pipeline tests on a synthetic sequence."""

from app.models.schemas import TrackerConfig
from app.vision.pipeline import SessionManager


def test_pipeline_produces_tracks_and_telemetry() -> None:
    manager = SessionManager()
    session = manager.create_session("highway-merge", TrackerConfig())
    for _ in range(12):
        session.step(1)
    record = session.current()
    assert record.telemetry.frame_index == 12
    assert record.telemetry.fps > 0
    assert len(record.annotated_jpeg) > 1000
    analytics = session.analytics()
    assert analytics.unique_tracks >= 1
    assert len(analytics.fps_history) >= 12
