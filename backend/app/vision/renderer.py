"""Annotated frame rendering for tracks, trails, zones, and HUD telemetry."""

from __future__ import annotations

import cv2
import numpy as np

from app.models.schemas import FrameTelemetry, TrackerConfig, ZoneDefinition
from app.vision.tracker import Track


CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (56, 189, 248),
    "truck": (251, 146, 60),
    "bus": (74, 222, 128),
    "pedestrian": (232, 121, 249),
    "cyclist": (45, 212, 191),
    "vehicle": (125, 211, 252),
}


def render_annotated_frame(
    frame: np.ndarray,
    tracks: list[Track],
    zones: list[ZoneDefinition],
    occupancy: dict[int, list[str]],
    telemetry: FrameTelemetry,
    config: TrackerConfig,
) -> np.ndarray:
    """Draw tracks, motion trails, zones, and a compact telemetry HUD."""
    canvas = frame.copy()
    overlay = canvas.copy()

    if config.show_zones:
        _draw_zones(overlay, zones)
        canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)

    if config.show_trails:
        for track in tracks:
            _draw_trail(canvas, track)

    for track in tracks:
        _draw_track(canvas, track, occupancy.get(track.track_id, []), config.show_labels)

    _draw_hud(canvas, telemetry)
    return canvas


def encode_jpeg(frame: np.ndarray, quality: int = 90) -> bytes:
    """Encode a BGR frame as JPEG bytes."""
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame")
    return buffer.tobytes()


def _draw_zones(canvas: np.ndarray, zones: list[ZoneDefinition]) -> None:
    for zone in zones:
        color = _hex_to_bgr(zone.color)
        pts = np.array([[int(p.x), int(p.y)] for p in zone.points], dtype=np.int32)
        if zone.kind == "counting_line" and len(pts) >= 2:
            cv2.line(canvas, tuple(pts[0]), tuple(pts[1]), color, 3, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[0]), 5, color, -1)
            cv2.circle(canvas, tuple(pts[1]), 5, color, -1)
            cv2.putText(
                canvas,
                zone.name,
                (int(pts[0][0]) + 8, int(pts[0][1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        elif len(pts) >= 3:
            cv2.fillPoly(canvas, [pts], color)
            cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                zone.name,
                (int(pts[0][0]) + 8, int(pts[0][1]) + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def _draw_trail(canvas: np.ndarray, track: Track) -> None:
    if len(track.trail) < 2:
        return
    color = CLASS_COLORS.get(track.class_name, (226, 232, 240))
    for i in range(1, len(track.trail)):
        alpha = i / len(track.trail)
        thickness = 1 if alpha < 0.55 else 2
        fade = tuple(int(c * (0.35 + 0.65 * alpha)) for c in color)
        p1 = (int(track.trail[i - 1][0]), int(track.trail[i - 1][1]))
        p2 = (int(track.trail[i][0]), int(track.trail[i][1]))
        cv2.line(canvas, p1, p2, fade, thickness, cv2.LINE_AA)


def _draw_track(
    canvas: np.ndarray,
    track: Track,
    zone_ids: list[str],
    show_labels: bool,
) -> None:
    color = CLASS_COLORS.get(track.class_name, (226, 232, 240))
    x1, y1, x2, y2 = [int(round(v)) for v in track.bbox]
    thickness = 3 if zone_ids else 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if not show_labels:
        return
    label = f"ID {track.track_id}  {track.class_name}  {track.confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    top = max(0, y1 - th - 8)
    cv2.rectangle(canvas, (x1, top), (x1 + tw + 10, top + th + 8), color, -1)
    cv2.putText(
        canvas,
        label,
        (x1 + 5, top + th + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (12, 16, 22),
        1,
        cv2.LINE_AA,
    )
    vx, vy = track.kf.velocity
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    cv2.arrowedLine(
        canvas,
        (cx, cy),
        (int(cx + vx * 3.0), int(cy + vy * 3.0)),
        color,
        2,
        cv2.LINE_AA,
        tipLength=0.35,
    )


def _draw_hud(canvas: np.ndarray, telemetry: FrameTelemetry) -> None:
    hud = (
        f"Frame {telemetry.frame_index + 1}   "
        f"Tracks {telemetry.track_count}   "
        f"FPS {telemetry.fps:.1f}   "
        f"Conf {telemetry.mean_confidence:.2f}   "
        f"IDSW {telemetry.id_switches}"
    )
    cv2.rectangle(canvas, (12, 12), (760, 46), (10, 14, 20), -1)
    cv2.putText(
        canvas,
        hud,
        (22, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    raw = value.lstrip("#")
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    return b, g, r
