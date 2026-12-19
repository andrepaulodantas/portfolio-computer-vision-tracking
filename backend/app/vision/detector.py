"""CPU-friendly detectors for synthetic palettes and uploaded frames."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.vision.tracker import Detection


@dataclass(frozen=True)
class ClassPalette:
    """HSV interval and display color for one semantic class."""

    class_name: str
    hsv_ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]
    min_area: int
    max_area: int
    min_aspect: float
    max_aspect: float


# Palettes match the procedural renderer so detection stays download-free.
SYNTHETIC_PALETTES: tuple[ClassPalette, ...] = (
    ClassPalette(
        class_name="car",
        hsv_ranges=(
            ((0, 90, 70), (10, 255, 255)),
            ((170, 90, 70), (180, 255, 255)),
            ((100, 80, 70), (130, 255, 255)),
        ),
        min_area=700,
        max_area=28000,
        min_aspect=0.7,
        max_aspect=4.0,
    ),
    ClassPalette(
        class_name="truck",
        hsv_ranges=(((11, 140, 80), (24, 255, 255)),),
        min_area=1800,
        max_area=42000,
        min_aspect=1.1,
        max_aspect=4.4,
    ),
    ClassPalette(
        class_name="bus",
        hsv_ranges=(((38, 70, 50), (85, 255, 230)),),
        min_area=2800,
        max_area=52000,
        min_aspect=1.2,
        max_aspect=4.6,
    ),
    ClassPalette(
        class_name="pedestrian",
        hsv_ranges=(((140, 70, 70), (168, 255, 255)),),
        min_area=180,
        max_area=4200,
        min_aspect=0.18,
        max_aspect=0.85,
    ),
    ClassPalette(
        class_name="cyclist",
        hsv_ranges=(((85, 80, 70), (99, 255, 255)),),
        min_area=280,
        max_area=7000,
        min_aspect=0.35,
        max_aspect=1.6,
    ),
)


class SyntheticSceneDetector:
    """Detect procedurally rendered actors by class-specific HSV segmentation."""

    def __init__(self, palettes: tuple[ClassPalette, ...] = SYNTHETIC_PALETTES) -> None:
        self.palettes = palettes

    def detect(self, frame: np.ndarray, confidence_threshold: float) -> list[Detection]:
        """Return bounding boxes whose color purity exceeds the confidence gate."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detections: list[Detection] = []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        for palette in self.palettes:
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in palette.hsv_ranges:
                mask = cv2.bitwise_or(
                    mask,
                    cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)),
                )
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < palette.min_area or area > palette.max_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                if h <= 1 or w <= 1:
                    continue
                aspect = w / float(h)
                if aspect < palette.min_aspect or aspect > palette.max_aspect:
                    continue
                roi = mask[y : y + h, x : x + w]
                fill = float(np.count_nonzero(roi)) / float(w * h)
                confidence = float(np.clip(0.35 + 0.65 * fill, 0.0, 0.99))
                if confidence < confidence_threshold:
                    continue
                detections.append(
                    Detection(
                        bbox=np.array([x, y, x + w, y + h], dtype=np.float32),
                        confidence=confidence,
                        class_name=palette.class_name,
                    )
                )
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections


class UploadFrameDetector:
    """Generic detector for user-supplied frames using motion and contour blobs."""

    def __init__(self) -> None:
        self._bg = cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=24, detectShadows=False)
        self._frames_seen = 0

    def reset(self) -> None:
        """Reset the background model between uploaded sequences."""
        self._bg = cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=24, detectShadows=False)
        self._frames_seen = 0

    def detect(self, frame: np.ndarray, confidence_threshold: float) -> list[Detection]:
        """Detect moving foreground blobs, with a contour fallback on the first frames."""
        self._frames_seen += 1
        detections = self._detect_motion_blobs(frame, confidence_threshold)
        if self._frames_seen <= 2 or not detections:
            detections.extend(self._detect_contour_blobs(frame, confidence_threshold))
        return self._nms(detections, iou_threshold=0.45)

    def _detect_contour_blobs(
        self, frame: np.ndarray, confidence_threshold: float
    ) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 60, 140)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        frame_area = float(frame.shape[0] * frame.shape[1])
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 400 or area > 0.4 * frame_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / float(max(h, 1))
            class_name = "pedestrian" if aspect < 0.75 and h > w else "vehicle"
            confidence = float(np.clip(0.42 + min(area / 9000.0, 0.45), 0.0, 0.92))
            if confidence < confidence_threshold:
                continue
            detections.append(
                Detection(
                    bbox=np.array([x, y, x + w, y + h], dtype=np.float32),
                    confidence=confidence,
                    class_name=class_name,
                )
            )
        return detections

    def _detect_motion_blobs(
        self, frame: np.ndarray, confidence_threshold: float
    ) -> list[Detection]:
        fg = self._bg.apply(frame)
        fg = cv2.medianBlur(fg, 5)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
        fg = cv2.dilate(fg, kernel, iterations=2)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        frame_area = float(frame.shape[0] * frame.shape[1])
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 350 or area > 0.35 * frame_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / float(max(h, 1))
            class_name = "pedestrian" if aspect < 0.75 and h > w else "vehicle"
            confidence = float(np.clip(0.4 + min(area / 8000.0, 0.5), 0.0, 0.95))
            if confidence < confidence_threshold:
                continue
            detections.append(
                Detection(
                    bbox=np.array([x, y, x + w, y + h], dtype=np.float32),
                    confidence=confidence,
                    class_name=class_name,
                )
            )
        return detections

    def _nms(self, detections: list[Detection], iou_threshold: float) -> list[Detection]:
        if not detections:
            return []
        boxes = [det.bbox for det in detections]
        scores = [det.confidence for det in detections]
        order = sorted(range(len(detections)), key=lambda i: scores[i], reverse=True)
        keep: list[Detection] = []
        while order:
            current = order.pop(0)
            keep.append(detections[current])
            remaining: list[int] = []
            for idx in order:
                if _iou(boxes[current], boxes[idx]) < iou_threshold:
                    remaining.append(idx)
            order = remaining
        return keep


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    xx1 = max(float(box_a[0]), float(box_b[0]))
    yy1 = max(float(box_a[1]), float(box_b[1]))
    xx2 = min(float(box_a[2]), float(box_b[2]))
    yy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union
