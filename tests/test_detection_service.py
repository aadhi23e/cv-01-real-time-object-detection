import numpy as np
import pytest

from app.schemas.detection import Detection
from app.services.detection_service import DetectionService


class FakeDetector:
    """Provide predictable detection results without loading YOLO."""

    def __init__(self) -> None:
        self.received_arguments: dict[str, object] = {}

    def detect(
        self,
        image: np.ndarray,
        confidence: float = 0.25,
        device: str = "auto",
        image_size: int = 640,
    ) -> list[Detection]:
        self.received_arguments = {
            "image": image,
            "confidence": confidence,
            "device": device,
            "image_size": image_size,
        }

        return [
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.95,
                x1=100.0,
                y1=50.0,
                x2=300.0,
                y2=400.0,
            )
        ]


def test_process_image_returns_detection_result() -> None:
    detector = FakeDetector()
    service = DetectionService(detector)

    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = service.process_image(image)

    assert result.image_width == 640
    assert result.image_height == 480
    assert len(result.detections) == 1
    assert result.detections[0].class_name == "person"
    assert result.detections[0].confidence == 0.95
    assert result.inference_time_ms >= 0


def test_process_image_forwards_detection_parameters() -> None:
    detector = FakeDetector()
    service = DetectionService(detector)

    image = np.zeros((480, 640, 3), dtype=np.uint8)

    service.process_image(
        image=image,
        confidence=0.7,
        device="cuda",
        image_size=1280,
    )

    assert detector.received_arguments["confidence"] == 0.7
    assert detector.received_arguments["device"] == "cuda"
    assert detector.received_arguments["image_size"] == 1280


def test_process_image_returns_empty_detections() -> None:
    class EmptyDetector:
        def detect(
            self,
            image: np.ndarray,
            confidence: float = 0.25,
            device: str = "auto",
            image_size: int = 640,
        ) -> list[Detection]:
            return []

    service = DetectionService(EmptyDetector())
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = service.process_image(image)

    assert result.detections == ()


def test_process_image_rejects_empty_image() -> None:
    service = DetectionService(FakeDetector())
    image = np.array([])

    with pytest.raises(ValueError, match="cannot be empty"):
        service.process_image(image)
