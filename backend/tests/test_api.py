"""API integration tests for sessions, frames, and live configuration."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "TrackSight"


def test_list_sequences() -> None:
    response = client.get("/api/sequences")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload) >= 3
    assert payload[0]["frame_count"] > 0


def test_session_lifecycle_and_live_thresholds() -> None:
    created = client.post("/api/sessions", json={"sequence_id": "urban-intersection"})
    assert created.status_code == 200
    session = created.json()
    session_id = session["session_id"]
    assert session["frame_index"] == 0
    assert session["telemetry"]["track_count"] >= 0

    stepped = client.post(f"/api/sessions/{session_id}/step", params={"delta": 1})
    assert stepped.status_code == 200
    assert stepped.json()["frame_index"] == 1

    frame = client.get(f"/api/sessions/{session_id}/frame")
    assert frame.status_code == 200
    assert frame.headers["content-type"] == "image/jpeg"
    assert len(frame.content) > 1000

    updated = client.patch(
        f"/api/sessions/{session_id}/config",
        json={
            "confidence_threshold": 0.55,
            "iou_threshold": 0.25,
            "max_age": 10,
            "min_hits": 2,
            "show_trails": True,
            "show_zones": True,
            "show_labels": True,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["config"]["confidence_threshold"] == 0.55

    analytics = client.get(f"/api/sessions/{session_id}/analytics")
    assert analytics.status_code == 200
    body = analytics.json()
    assert "fps_history" in body
    assert "tracks" in body

    missing = client.get("/api/sessions/does-not-exist")
    assert missing.status_code == 404
