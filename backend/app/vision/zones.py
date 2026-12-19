"""Zone intrusion and counting-line analytics."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.models.schemas import Point, ZoneDefinition, ZoneEvent
from app.vision.geometry import centroid, point_in_polygon, segments_intersect
from app.vision.tracker import Track


@dataclass
class ZoneMonitor:
    """Stateful monitor for ROI intrusion and directed line crossings."""

    zones: list[ZoneDefinition]
    previous_centroids: dict[int, tuple[float, float]] = field(default_factory=dict)
    intrusion_pairs: set[tuple[str, int]] = field(default_factory=set)
    crossed_pairs: set[tuple[str, int]] = field(default_factory=set)
    total_intrusions: int = 0
    total_line_crossings: int = 0

    def reset(self) -> None:
        """Clear temporal state while keeping the configured zones."""
        self.previous_centroids.clear()
        self.intrusion_pairs.clear()
        self.crossed_pairs.clear()
        self.total_intrusions = 0
        self.total_line_crossings = 0

    def update_zones(self, zones: list[ZoneDefinition]) -> None:
        """Replace zone geometry and reset counters."""
        self.zones = zones
        self.reset()

    def evaluate(self, tracks: list[Track], frame_index: int) -> tuple[list[ZoneEvent], dict[int, list[str]]]:
        """Evaluate tracks against zones and return events plus per-track occupancy."""
        events: list[ZoneEvent] = []
        occupancy: dict[int, list[str]] = {track.track_id: [] for track in tracks}

        for track in tracks:
            cx, cy = centroid(track.bbox)
            previous = self.previous_centroids.get(track.track_id)
            for zone in self.zones:
                polygon = [(point.x, point.y) for point in zone.points]
                if zone.kind == "intrusion":
                    if point_in_polygon(cx, cy, polygon):
                        occupancy[track.track_id].append(zone.zone_id)
                        key = (zone.zone_id, track.track_id)
                        if key not in self.intrusion_pairs:
                            self.intrusion_pairs.add(key)
                            self.total_intrusions += 1
                            events.append(
                                ZoneEvent(
                                    zone_id=zone.zone_id,
                                    zone_name=zone.name,
                                    kind="intrusion",
                                    track_id=track.track_id,
                                    class_name=track.class_name,
                                    frame_index=frame_index,
                                )
                            )
                elif zone.kind == "counting_line" and previous is not None and len(polygon) >= 2:
                    line_a, line_b = polygon[0], polygon[1]
                    if segments_intersect(previous, (cx, cy), line_a, line_b):
                        key = (zone.zone_id, track.track_id)
                        if key not in self.crossed_pairs:
                            self.crossed_pairs.add(key)
                            self.total_line_crossings += 1
                            events.append(
                                ZoneEvent(
                                    zone_id=zone.zone_id,
                                    zone_name=zone.name,
                                    kind="counting_line",
                                    track_id=track.track_id,
                                    class_name=track.class_name,
                                    frame_index=frame_index,
                                )
                            )
            self.previous_centroids[track.track_id] = (cx, cy)

        return events, occupancy


def default_point(x: float, y: float) -> Point:
    """Helper to construct a schema point."""
    return Point(x=x, y=y)
