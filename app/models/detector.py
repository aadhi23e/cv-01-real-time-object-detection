from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from ultralytics import YOLO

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

        results = self._model.predict(
            source=image,
            conf=confidence,
            imgsz=image_size,
            device=resolved_device,
            verbose=False,
        )

        detections: list[Detection] = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = result.names[class_id]

                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=float(box.conf.item()),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        return detections
