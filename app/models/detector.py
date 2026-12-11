from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
from ultralytics import YOLO  # type: ignore[attr-defined]
from ultralytics.engine.results import Results

from app.schemas.detection import Detection


class Detector(Protocol):
    """Contract for object detection implementations."""

    def detect(
        self,
        image: np.ndarray,
        confidence: float = 0.25,
        device: str = "auto",
        image_size: int = 640,
    ) -> list[Detection]:
        """Detect objects in an image."""


class YOLODetector:
    """Perform object detection using a pretrained YOLO model."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model weights not found: {model_path}")

        self._model = YOLO(str(model_path))

    @staticmethod
    def resolve_device(device: str) -> str:
        """Resolve the requested inference device."""

        if device == "auto":
            return "0" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is not available.")

        if device not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {device}")

        return "0" if device == "cuda" else "cpu"

    def detect(
        self,
        image: np.ndarray,
        confidence: float = 0.25,
        device: str = "auto",
        image_size: int = 640,
    ) -> list[Detection]:
        """Run YOLO inference and return structured detections."""

        if image.size == 0:
            raise ValueError("Input image cannot be empty.")

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")

        if image_size <= 0:
            raise ValueError("Image size must be greater than zero.")

        resolved_device = self.resolve_device(device)

        raw_results = self._model.predict(
            source=image,
            conf=confidence,
            imgsz=image_size,
            device=resolved_device,
            verbose=False,
        )

        results = cast(list[Results], raw_results)
        detections: list[Detection] = []

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            for index in range(len(boxes)):
                class_id = int(boxes.cls[index].item())
                class_name = result.names[class_id]

                coordinates = boxes.xyxy[index]

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=float(boxes.conf[index].item()),
                        x1=float(coordinates[0].item()),
                        y1=float(coordinates[1].item()),
                        x2=float(coordinates[2].item()),
                        y2=float(coordinates[3].item()),
                    )
                )

        return detections
