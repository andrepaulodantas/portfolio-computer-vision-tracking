"""Deterministic sequence and detector tests."""

import numpy as np

from app.vision.detector import SyntheticSceneDetector
from app.vision.sequences import SequenceLibrary


def test_sequence_frames_are_deterministic() -> None:
    library = SequenceLibrary()
    first = library.render_frame("urban-intersection", 12)
    second = library.render_frame("urban-intersection", 12)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (720, 1280, 3)


def test_detector_finds_actors_on_urban_frame() -> None:
    library = SequenceLibrary()
    frame = library.render_frame("urban-intersection", 20)
    detections = SyntheticSceneDetector().detect(frame, confidence_threshold=0.4)
    assert len(detections) >= 4
    classes = {item.class_name for item in detections}
    assert "car" in classes or "bus" in classes or "truck" in classes


def test_catalog_contains_three_scenes() -> None:
    library = SequenceLibrary()
    ids = {item.sequence_id for item in library.list_sequences()}
    assert ids == {"urban-intersection", "warehouse-corridor", "highway-merge"}
