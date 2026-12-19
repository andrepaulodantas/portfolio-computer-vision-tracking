"""Deterministic procedural traffic and corridor sequences for CPU-only demos."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.models.schemas import SequenceSummary, ZoneDefinition
from app.vision.zones import default_point


WIDTH = 1280
HEIGHT = 720


@dataclass(frozen=True)
class Actor:
    """Ground-truth actor with linear motion across a frame interval."""

    actor_id: int
    class_name: str
    color: tuple[int, int, int]
    width: int
    height: int
    x0: float
    y0: float
    vx: float
    vy: float
    start: int
    end: int

    def visible_at(self, frame_index: int) -> bool:
        return self.start <= frame_index <= self.end

    def box_at(self, frame_index: int) -> np.ndarray:
        t = frame_index - self.start
        x1 = self.x0 + self.vx * t
        y1 = self.y0 + self.vy * t
        return np.array([x1, y1, x1 + self.width, y1 + self.height], dtype=np.float32)


@dataclass
class SequenceSpec:
    """Built-in sequence definition with actors, backdrop, and default zones."""

    sequence_id: str
    name: str
    description: str
    frame_count: int
    fps: float
    scene: str
    actors: list[Actor]
    zones: list[ZoneDefinition]


def _urban_actors() -> list[Actor]:
    return [
        Actor(1, "car", (36, 42, 214), 118, 52, -140, 392, 12.6, 0.0, 0, 71),
        Actor(2, "car", (214, 86, 38), 112, 50, 1380, 468, -11.4, 0.0, 0, 71),
        Actor(3, "bus", (48, 168, 62), 188, 70, -220, 322, 8.4, 0.0, 4, 71),
        Actor(4, "truck", (28, 128, 232), 156, 64, 1320, 278, -9.2, 0.0, 2, 71),
        Actor(5, "car", (42, 38, 196), 108, 48, 598, 760, 0.0, -8.6, 0, 71),
        Actor(6, "car", (208, 78, 46), 110, 50, 742, -80, 0.0, 8.1, 6, 71),
        Actor(7, "pedestrian", (196, 46, 186), 22, 52, 548, 612, 1.6, -3.4, 0, 71),
        Actor(8, "pedestrian", (188, 58, 204), 22, 50, 790, 118, -1.4, 3.2, 8, 71),
        Actor(9, "cyclist", (210, 196, 36), 46, 42, -60, 548, 7.2, 0.0, 10, 71),
        Actor(10, "car", (38, 46, 220), 114, 50, -180, 404, 13.4, 0.0, 32, 71),
        Actor(11, "pedestrian", (204, 52, 176), 20, 48, 500, 140, 1.1, 2.8, 18, 71),
        Actor(12, "truck", (32, 118, 226), 150, 62, 1400, 286, -8.8, 0.0, 40, 71),
    ]


def _corridor_actors() -> list[Actor]:
    return [
        Actor(1, "pedestrian", (198, 50, 188), 26, 62, 80, 430, 4.8, -0.4, 0, 63),
        Actor(2, "pedestrian", (186, 62, 206), 24, 58, 1180, 360, -4.4, 0.3, 0, 63),
        Actor(3, "pedestrian", (204, 44, 176), 25, 60, 200, 520, 3.6, -1.1, 6, 63),
        Actor(4, "pedestrian", (192, 56, 198), 24, 56, 1040, 500, -3.9, -0.6, 4, 63),
        Actor(5, "cyclist", (208, 198, 40), 52, 46, -40, 470, 6.6, 0.0, 12, 63),
        Actor(6, "pedestrian", (200, 48, 184), 23, 57, 640, 680, 0.4, -4.2, 0, 63),
        Actor(7, "pedestrian", (190, 60, 210), 25, 59, 720, 80, -0.3, 3.8, 10, 63),
        Actor(8, "pedestrian", (206, 42, 172), 22, 54, 40, 300, 5.1, 0.8, 22, 63),
        Actor(9, "cyclist", (214, 190, 32), 50, 44, 1300, 400, -6.1, 0.2, 18, 63),
    ]


def _highway_actors() -> list[Actor]:
    return [
        Actor(1, "car", (34, 40, 216), 124, 50, -160, 250, 16.8, 0.0, 0, 67),
        Actor(2, "car", (210, 82, 40), 118, 48, -80, 330, 14.2, 0.0, 0, 67),
        Actor(3, "truck", (30, 124, 230), 168, 62, -240, 418, 11.4, 0.0, 0, 67),
        Actor(4, "bus", (46, 170, 58), 196, 68, 1400, 168, -13.6, 0.0, 0, 67),
        Actor(5, "car", (40, 44, 200), 116, 48, 1360, 248, -15.1, 0.0, 3, 67),
        Actor(6, "car", (214, 76, 44), 120, 50, -200, 512, 17.4, 0.0, 8, 67),
        Actor(7, "truck", (26, 116, 224), 160, 60, 1480, 336, -12.2, 0.0, 10, 67),
        Actor(8, "car", (38, 36, 208), 112, 46, -40, 250, 15.6, 0.0, 28, 67),
        Actor(9, "car", (206, 88, 36), 114, 48, 980, 512, 13.8, 0.0, 16, 67),
        Actor(10, "bus", (52, 164, 64), 190, 66, -260, 160, 10.8, 0.0, 30, 67),
        Actor(11, "car", (42, 48, 218), 118, 48, 1500, 420, -14.6, 0.0, 28, 67),
    ]


SEQUENCES: dict[str, SequenceSpec] = {
    "urban-intersection": SequenceSpec(
        sequence_id="urban-intersection",
        name="Urban Intersection",
        description="Downtown four-way junction with mixed vehicles, cyclists, and pedestrians.",
        frame_count=72,
        fps=12.0,
        scene="urban",
        actors=_urban_actors(),
        zones=[
            ZoneDefinition(
                zone_id="crosswalk-count",
                name="Eastbound Count Line",
                kind="counting_line",
                points=[default_point(430, 300), default_point(430, 560)],
                color="#22d3ee",
            ),
            ZoneDefinition(
                zone_id="plaza-roi",
                name="Pedestrian Plaza",
                kind="intrusion",
                points=[
                    default_point(470, 560),
                    default_point(810, 560),
                    default_point(810, 700),
                    default_point(470, 700),
                ],
                color="#f59e0b",
            ),
        ],
    ),
    "warehouse-corridor": SequenceSpec(
        sequence_id="warehouse-corridor",
        name="Warehouse Corridor",
        description="Indoor logistics corridor with staff, cyclists, and a restricted cage.",
        frame_count=64,
        fps=12.0,
        scene="corridor",
        actors=_corridor_actors(),
        zones=[
            ZoneDefinition(
                zone_id="door-count",
                name="North Door Counter",
                kind="counting_line",
                points=[default_point(180, 220), default_point(1100, 220)],
                color="#22d3ee",
            ),
            ZoneDefinition(
                zone_id="cage-roi",
                name="Restricted Cage",
                kind="intrusion",
                points=[
                    default_point(860, 430),
                    default_point(1220, 430),
                    default_point(1220, 680),
                    default_point(860, 680),
                ],
                color="#f97316",
            ),
        ],
    ),
    "highway-merge": SequenceSpec(
        sequence_id="highway-merge",
        name="Highway Merge",
        description="Multi-lane highway with fast traffic, trucks, and a merge gore area.",
        frame_count=68,
        fps=14.0,
        scene="highway",
        actors=_highway_actors(),
        zones=[
            ZoneDefinition(
                zone_id="gantry-count",
                name="Gantry Count Line",
                kind="counting_line",
                points=[default_point(560, 120), default_point(560, 620)],
                color="#22d3ee",
            ),
            ZoneDefinition(
                zone_id="gore-roi",
                name="Merge Gore",
                kind="intrusion",
                points=[
                    default_point(980, 470),
                    default_point(1260, 430),
                    default_point(1260, 700),
                    default_point(900, 700),
                ],
                color="#f43f5e",
            ),
        ],
    ),
}


class SequenceLibrary:
    """In-memory catalog of deterministic synthetic sequences."""

    def __init__(self) -> None:
        self._frame_cache: dict[tuple[str, int], np.ndarray] = {}

    def list_sequences(self) -> list[SequenceSummary]:
        """Return catalog metadata for every built-in sequence."""
        return [self.summary(spec.sequence_id) for spec in SEQUENCES.values()]

    def summary(self, sequence_id: str) -> SequenceSummary:
        spec = self.get_spec(sequence_id)
        return SequenceSummary(
            sequence_id=spec.sequence_id,
            name=spec.name,
            description=spec.description,
            frame_count=spec.frame_count,
            width=WIDTH,
            height=HEIGHT,
            fps=spec.fps,
            source="synthetic",
            default_zones=spec.zones,
        )

    def get_spec(self, sequence_id: str) -> SequenceSpec:
        if sequence_id not in SEQUENCES:
            raise KeyError(sequence_id)
        return SEQUENCES[sequence_id]

    def render_frame(self, sequence_id: str, frame_index: int) -> np.ndarray:
        """Render a deterministic BGR frame for the requested sequence index."""
        spec = self.get_spec(sequence_id)
        if frame_index < 0 or frame_index >= spec.frame_count:
            raise IndexError(frame_index)
        cache_key = (sequence_id, frame_index)
        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        canvas = _render_backdrop(spec.scene, frame_index)
        for actor in spec.actors:
            if not actor.visible_at(frame_index):
                continue
            box = actor.box_at(frame_index)
            _draw_actor(canvas, actor, box)
        self._frame_cache[cache_key] = canvas
        return canvas.copy()

    def ground_truth(
        self, sequence_id: str, frame_index: int
    ) -> tuple[list[int], list[np.ndarray], list[str]]:
        """Return visible ground-truth IDs, boxes, and class names."""
        spec = self.get_spec(sequence_id)
        ids: list[int] = []
        boxes: list[np.ndarray] = []
        classes: list[str] = []
        for actor in spec.actors:
            if not actor.visible_at(frame_index):
                continue
            box = actor.box_at(frame_index)
            if box[2] < 0 or box[0] > WIDTH or box[3] < 0 or box[1] > HEIGHT:
                continue
            ids.append(actor.actor_id)
            boxes.append(box)
            classes.append(actor.class_name)
        return ids, boxes, classes


def _render_backdrop(scene: str, frame_index: int) -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if scene == "urban":
        _draw_urban(canvas, frame_index)
    elif scene == "corridor":
        _draw_corridor(canvas, frame_index)
    else:
        _draw_highway(canvas, frame_index)
    return canvas


def _draw_urban(canvas: np.ndarray, frame_index: int) -> None:
    canvas[:] = (58, 52, 46)
    cv2.rectangle(canvas, (0, 0), (WIDTH, 210), (92, 78, 68), -1)
    _draw_building(canvas, 20, 28, 210, 170, (78, 70, 64), frame_index)
    _draw_building(canvas, 250, 18, 180, 180, (70, 64, 60), frame_index + 3)
    _draw_building(canvas, 860, 22, 190, 176, (74, 66, 62), frame_index + 1)
    _draw_building(canvas, 1070, 34, 190, 164, (82, 72, 66), frame_index + 5)
    cv2.rectangle(canvas, (0, 210), (WIDTH, 268), (118, 112, 104), -1)
    cv2.rectangle(canvas, (0, 560), (WIDTH, 620), (118, 112, 104), -1)
    cv2.rectangle(canvas, (0, 268), (WIDTH, 560), (62, 64, 68), -1)
    cv2.rectangle(canvas, (560, 210), (760, 720), (62, 64, 68), -1)
    _asphalt_noise(canvas, 268, 560)
    for x in range(0, WIDTH, 46):
        cv2.rectangle(canvas, (x, 408), (x + 24, 416), (210, 210, 206), -1)
    cv2.line(canvas, (0, 300), (540, 300), (200, 200, 196), 2)
    cv2.line(canvas, (780, 300), (WIDTH, 300), (200, 200, 196), 2)
    cv2.line(canvas, (0, 530), (540, 530), (200, 200, 196), 2)
    cv2.line(canvas, (780, 530), (WIDTH, 530), (200, 200, 196), 2)
    for i in range(8):
        y = 276 + i * 34
        cv2.rectangle(canvas, (575, y), (745, y + 16), (226, 226, 222), -1)
    cv2.rectangle(canvas, (0, 620), (WIDTH, HEIGHT), (96, 92, 86), -1)
    _draw_signal(canvas, 530, 250, frame_index)
    _draw_signal(canvas, 790, 540, frame_index + 8)


def _draw_corridor(canvas: np.ndarray, frame_index: int) -> None:
    canvas[:] = (46, 48, 52)
    cv2.rectangle(canvas, (0, 0), (WIDTH, 180), (58, 60, 66), -1)
    cv2.rectangle(canvas, (0, 180), (WIDTH, 640), (72, 74, 78), -1)
    cv2.rectangle(canvas, (0, 640), (WIDTH, HEIGHT), (54, 56, 60), -1)
    for x in range(40, WIDTH, 160):
        shade = 64 + ((x + frame_index) % 12)
        cv2.rectangle(canvas, (x, 40), (x + 90, 150), (shade, shade + 2, shade + 6), -1)
        cv2.rectangle(canvas, (x + 10, 52), (x + 80, 138), (88, 96, 104), -1)
    for y in range(220, 620, 70):
        cv2.line(canvas, (0, y), (WIDTH, y), (86, 88, 92), 1)
    cv2.rectangle(canvas, (860, 430), (1220, 680), (50, 54, 48), -1)
    cv2.rectangle(canvas, (860, 430), (1220, 680), (90, 110, 80), 2)
    for x in range(880, 1210, 28):
        cv2.line(canvas, (x, 430), (x, 680), (78, 92, 70), 1)
    cv2.putText(
        canvas,
        "RESTRICTED",
        (930, 470),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (120, 140, 110),
        2,
        cv2.LINE_AA,
    )


def _draw_highway(canvas: np.ndarray, frame_index: int) -> None:
    canvas[:] = (72, 92, 78)
    cv2.rectangle(canvas, (0, 0), (WIDTH, 110), (118, 132, 150), -1)
    cv2.rectangle(canvas, (0, 110), (WIDTH, 640), (58, 60, 64), -1)
    cv2.rectangle(canvas, (0, 640), (WIDTH, HEIGHT), (70, 88, 74), -1)
    _asphalt_noise(canvas, 110, 640)
    cv2.rectangle(canvas, (0, 110), (WIDTH, 128), (86, 88, 90), -1)
    cv2.rectangle(canvas, (0, 622), (WIDTH, 640), (86, 88, 90), -1)
    dash_offset = (frame_index * 10) % 48
    for lane_y in (210, 300, 390, 480):
        for x in range(-48 + dash_offset, WIDTH, 48):
            cv2.rectangle(canvas, (x, lane_y), (x + 26, lane_y + 6), (214, 214, 210), -1)
    pts = np.array([[980, 640], [1260, 430], [1280, 430], [1280, 700], [900, 700]], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], (52, 70, 56))
    cv2.polylines(canvas, [pts], True, (180, 180, 80), 2)


def _draw_building(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    seed: int,
) -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
    rng = np.random.default_rng(seed + x)
    for row in range(y + 12, y + h - 16, 22):
        for col in range(x + 10, x + w - 14, 20):
            lit = (118, 108, 96) if rng.random() > 0.45 else (52, 50, 48)
            cv2.rectangle(canvas, (col, row), (col + 10, row + 12), lit, -1)


def _draw_signal(canvas: np.ndarray, x: int, y: int, frame_index: int) -> None:
    cv2.rectangle(canvas, (x, y), (x + 18, y + 46), (28, 28, 30), -1)
    phase = (frame_index // 18) % 3
    colors = [(40, 40, 180), (40, 170, 180), (40, 160, 50)]
    for i, color in enumerate(colors):
        active = color if i == phase else (30, 30, 32)
        cv2.circle(canvas, (x + 9, y + 10 + i * 14), 5, active, -1)


def _asphalt_noise(canvas: np.ndarray, y0: int, y1: int) -> None:
    rng = np.random.default_rng(17)
    noise = rng.integers(-8, 9, size=(y1 - y0, WIDTH, 1), dtype=np.int16)
    region = canvas[y0:y1].astype(np.int16) + noise
    canvas[y0:y1] = np.clip(region, 0, 255).astype(np.uint8)


def _draw_actor(canvas: np.ndarray, actor: Actor, box: np.ndarray) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if actor.class_name == "pedestrian":
        _draw_pedestrian(canvas, x1, y1, x2, y2, actor.color)
    elif actor.class_name == "cyclist":
        _draw_cyclist(canvas, x1, y1, x2, y2, actor.color)
    else:
        _draw_vehicle(canvas, x1, y1, x2, y2, actor.color, actor.class_name)


def _draw_vehicle(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    class_name: str,
) -> None:
    shadow = (28, 28, 30)
    cv2.ellipse(
        canvas,
        ((x1 + x2) // 2, y2 + 4),
        (max(8, (x2 - x1) // 2), 6),
        0,
        0,
        360,
        shadow,
        -1,
    )
    cv2.rectangle(canvas, (x1, y1 + 8), (x2, y2), color, -1)
    roof_y = y1 if class_name != "car" else y1 + 4
    inset = 16 if class_name == "car" else 10
    darker = tuple(max(0, c - 40) for c in color)
    cv2.rectangle(canvas, (x1 + inset, roof_y), (x2 - inset, y1 + 22), darker, -1)
    window = (36, 40, 46)
    cv2.rectangle(canvas, (x1 + inset + 4, roof_y + 3), (x2 - inset - 4, y1 + 20), window, -1)
    cv2.circle(canvas, (x1 + 16, y2 - 2), 7, (22, 22, 24), -1)
    cv2.circle(canvas, (x2 - 16, y2 - 2), 7, (22, 22, 24), -1)
    cv2.circle(canvas, (x2 - 6, y1 + 28), 3, (180, 210, 230), -1)
    cv2.circle(canvas, (x1 + 6, y1 + 28), 3, (40, 40, 160), -1)


def _draw_pedestrian(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
) -> None:
    cx = (x1 + x2) // 2
    cv2.circle(canvas, (cx, y1 + 8), 7, (90, 110, 140), -1)
    cv2.rectangle(canvas, (x1 + 3, y1 + 16), (x2 - 3, y2 - 12), color, -1)
    cv2.line(canvas, (cx - 4, y2 - 12), (cx - 6, y2), color, 3)
    cv2.line(canvas, (cx + 4, y2 - 12), (cx + 6, y2), color, 3)


def _draw_cyclist(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
) -> None:
    cv2.circle(canvas, (x1 + 10, y2 - 6), 8, (30, 30, 32), 2)
    cv2.circle(canvas, (x2 - 10, y2 - 6), 8, (30, 30, 32), 2)
    cv2.line(canvas, (x1 + 10, y2 - 6), (x2 - 10, y2 - 6), color, 2)
    cv2.rectangle(canvas, (x1 + 12, y1 + 10), (x2 - 12, y2 - 14), color, -1)
    cv2.circle(canvas, ((x1 + x2) // 2, y1 + 8), 6, (90, 110, 140), -1)
