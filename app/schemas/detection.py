from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Detection:
    """Represent a single detected object."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Represent the result of processing an image."""

    detections: tuple[Detection, ...]
    inference_time_ms: float
    image_width: int
    image_height: int
