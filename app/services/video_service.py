from pathlib import Path

import cv2
import numpy as np


class VideoService:
    """Manage video capture and sequential frame reading."""

    def __init__(self, source: str | Path | int) -> None:
        video_source = str(source) if isinstance(source, Path) else source

        self._capture = cv2.VideoCapture(video_source)

        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(f"Could not open video source: {source}")

    @property
    def fps(self) -> float:
        """Return source FPS, using 30 as a fallback."""
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else 30.0

    @property
    def width(self) -> int:
        """Return source frame width."""
        return int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        """Return source frame height."""
        return int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def frame_count(self) -> int:
        """Return the reported number of frames."""
        return int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def read_frame(self) -> np.ndarray | None:
        """Read the next frame, or return None when finished."""
        success, frame = self._capture.read()

        if not success:
            return None

        return frame

    def release(self) -> None:
        """Release the underlying video capture resource."""
        self._capture.release()

    def __enter__(self) -> VideoService:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        self.release()
