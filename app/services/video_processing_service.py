import logging
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2

from app.services.annotation_service import annotate_frame
from app.services.detection_service import DetectionService

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VideoProcessingResult:
    """Store an annotated video and its aggregate detection statistics."""

    video_bytes: bytes
    frame_count: int
    processed_frames: int
    total_objects: int
    class_counts: dict[str, int]
    average_inference_time_ms: float
    processing_fps: float
    width: int
    height: int
    source_fps: float


def _encode_for_browser(
    input_path: Path,
    output_path: Path,
) -> None:
    """Encode the processed video as browser-compatible H.264 MP4."""

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg is not installed or is not available in PATH.")

    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(input_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError("Could not start the FFmpeg encoder.") from exc

    if completed.returncode != 0:
        logger.error("FFmpeg encoding failed: %s", completed.stderr[-3000:])
        raise RuntimeError(
            "Could not encode the generated video for browser playback. "
            f"FFmpeg error: {completed.stderr[-1000:]}"
        )

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg produced an empty output video.")


def process_video(
    input_path: Path,
    detection_service: DetectionService,
    confidence: float,
    device: str,
    image_size: int,
    progress_callback: Callable[[float], None] | None = None,
) -> VideoProcessingResult:
    """Detect objects in every frame and encode a browser-compatible MP4."""

    capture = cv2.VideoCapture(str(input_path))

    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video: {input_path.name}")

    writer: cv2.VideoWriter | None = None

    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            raise RuntimeError("The video has invalid frame dimensions.")

        if source_fps <= 0:
            source_fps = 30.0

        with tempfile.TemporaryDirectory(prefix="vision_lab_") as directory:
            temporary_directory = Path(directory)
            intermediate_path = temporary_directory / "annotated.mp4"
            output_path = temporary_directory / "generated.mp4"

            opencv = cast(Any, cv2)
            fourcc = opencv.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(intermediate_path),
                fourcc,
                source_fps,
                (width, height),
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "Could not initialize the intermediate video writer."
                )

            class_counts: Counter[str] = Counter()
            total_inference_time_ms = 0.0
            processed_frames = 0

            while True:
                success, frame = capture.read()

                if not success:
                    break

                detection_result = detection_service.process_image(
                    image=frame,
                    confidence=confidence,
                    device=device,
                    image_size=image_size,
                )

                annotated_frame = annotate_frame(
                    frame,
                    detection_result.detections,
                )

                writer.write(annotated_frame)

                processed_frames += 1
                total_inference_time_ms += detection_result.inference_time_ms

                class_counts.update(
                    detection.class_name for detection in detection_result.detections
                )

                if progress_callback is not None and frame_count > 0:
                    progress_callback(min(processed_frames / frame_count, 1.0))

            writer.release()
            writer = None

            if processed_frames == 0:
                raise RuntimeError("No video frames could be processed.")

            if not intermediate_path.is_file():
                raise RuntimeError("The intermediate video was not created.")

            _encode_for_browser(
                input_path=intermediate_path,
                output_path=output_path,
            )

            processing_fps = (
                processed_frames / (total_inference_time_ms / 1000)
                if total_inference_time_ms > 0
                else 0.0
            )

            # H.264 yuv420p requires even frame dimensions.
            output_width = width + (width % 2)
            output_height = height + (height % 2)

            logger.info(
                "Video processing completed: frames=%d, objects=%d, "
                "resolution=%dx%d, fps=%.2f",
                processed_frames,
                sum(class_counts.values()),
                output_width,
                output_height,
                source_fps,
            )

            return VideoProcessingResult(
                video_bytes=output_path.read_bytes(),
                frame_count=frame_count,
                processed_frames=processed_frames,
                total_objects=sum(class_counts.values()),
                class_counts=dict(class_counts.most_common()),
                average_inference_time_ms=(total_inference_time_ms / processed_frames),
                processing_fps=processing_fps,
                width=output_width,
                height=output_height,
                source_fps=source_fps,
            )

    finally:
        capture.release()

        if writer is not None:
            writer.release()
