from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.video_service import VideoService


class FakeVideoCapture:
    """Simulate an OpenCV video capture."""

    def __init__(self) -> None:
        self.released = False
        self.frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

    def isOpened(self) -> bool:
        return True

    def get(self, property_id: int) -> float:
        properties = {
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_WIDTH: 640.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
            cv2.CAP_PROP_FRAME_COUNT: 100.0,
        }
        return properties.get(property_id, 0.0)

    def read(self) -> tuple[bool, np.ndarray]:
        if self.frames:
            return True, self.frames.pop(0)

        return False, np.array([])

    def release(self) -> None:
        self.released = True


def test_video_service_reads_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeVideoCapture()

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda source: capture,
    )

    with VideoService(Path("fake.mp4")) as video:
        frame = video.read_frame()

        assert frame is not None
        assert frame.shape == (480, 640, 3)


def test_video_service_reads_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeVideoCapture()

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda source: capture,
    )

    with VideoService("fake.mp4") as video:
        assert video.fps == 30.0
        assert video.width == 640
        assert video.height == 480
        assert video.frame_count == 100


def test_video_service_returns_none_at_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeVideoCapture()

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda source: capture,
    )

    with VideoService("fake.mp4") as video:
        video.read_frame()
        assert video.read_frame() is None


def test_video_service_releases_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = FakeVideoCapture()

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda source: capture,
    )

    with VideoService("fake.mp4"):
        pass

    assert capture.released


def test_video_service_rejects_invalid_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InvalidCapture:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda source: InvalidCapture(),
    )

    with pytest.raises(RuntimeError, match="Could not open video source"):
        VideoService("invalid.mp4")
