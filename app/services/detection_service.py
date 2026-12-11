from time import perf_counter

import numpy as np

from app.models.detector import Detector
from app.schemas.detection import DetectionResult


class DetectionService:
    """Coordinate image detection and produce application results."""

    def __init__(self, detector: Detector) -> None:
        self._detector = detector

    def process_image(
        self,
        image: np.ndarray,
        confidence: float = 0.25,
        device: str = "auto",
        image_size: int = 640,
    ) -> DetectionResult:
        """Process an image and return its detection results."""

        if image.size == 0:
            raise ValueError("Input image cannot be empty.")

        height, width = image.shape[:2]

        start_time = perf_counter()

        detections = self._detector.detect(
            image=image,
            confidence=confidence,
            device=device,
            image_size=image_size,
        )

        inference_time_ms = (perf_counter() - start_time) * 1000

        return DetectionResult(
            detections=tuple(detections),
            inference_time_ms=inference_time_ms,
            image_width=width,
            image_height=height,
        )
