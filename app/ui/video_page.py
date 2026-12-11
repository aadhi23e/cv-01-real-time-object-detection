import base64
import hashlib
import html
import logging
import mimetypes
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import urlparse

import cv2
import streamlit as st
import streamlit.components.v1 as components
from yt_dlp import YoutubeDL  # type: ignore[import-untyped]

from app.services.detection_service import DetectionService
from app.services.video_processing_service import (
    VideoProcessingResult,
    process_video,
)
from app.ui.settings import DashboardSettings

logger = logging.getLogger(__name__)

VIDEO_RESULTS_KEY = "video_batch_results"
VIDEO_SELECTION_KEY = "video_selected_signature"
REMOTE_VIDEO_KEY = "remote_video_source"

VIDEO_PREVIEW_HEIGHT = 420


@dataclass(frozen=True, slots=True)
class VideoSource:
    """Represent an uploaded or downloaded video."""

    signature: str
    filename: str
    video_bytes: bytes
    source_type: str


def download_remote_video(url: str) -> VideoSource:
    """Download a direct or YouTube video URL."""

    parsed = urlparse(url.strip())

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Enter a valid HTTP or HTTPS video URL.")

    with tempfile.TemporaryDirectory() as directory:
        output_template = str(Path(directory) / "source.%(ext)s")

        options = {
            "format": "best[ext=mp4]/best",
            "outtmpl": output_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": 30,
        }

        try:
            with YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=True)
                downloaded_path = Path(downloader.prepare_filename(info))

        except Exception as exc:
            logger.exception("Remote video download failed.")
            raise RuntimeError(
                "Could not retrieve this video. Check its availability and URL."
            ) from exc

        if not downloaded_path.is_file():
            raise RuntimeError("The downloaded video file was not found.")

        video_bytes = downloaded_path.read_bytes()

        return VideoSource(
            signature=hashlib.sha256(video_bytes).hexdigest(),
            filename=(
                f"{Path(str(info.get('title') or 'video')).stem[:80]}"
                f"{downloaded_path.suffix}"
            ),
            video_bytes=video_bytes,
            source_type="Remote URL",
        )


def get_video_metadata(video: VideoSource) -> dict[str, str]:
    """Extract video metadata using OpenCV."""

    with tempfile.NamedTemporaryFile(
        suffix=Path(video.filename).suffix or ".mp4",
    ) as temporary_file:
        temporary_file.write(video.video_bytes)
        temporary_file.flush()

        capture = cv2.VideoCapture(temporary_file.name)

        try:
            if not capture.isOpened():
                raise RuntimeError("Could not read video metadata.")

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            duration = frame_count / fps if frame_count > 0 and fps > 0 else 0

            minutes, seconds = divmod(int(duration), 60)

            return {
                "Resolution": f"{width} × {height}",
                "FPS": f"{fps:.2f}" if fps > 0 else "Unavailable",
                "Frames": f"{frame_count:,}" if frame_count > 0 else "Unknown",
                "Duration": f"{minutes:02d}:{seconds:02d}",
                "File size": (f"{len(video.video_bytes) / (1024 * 1024):.2f} MB"),
            }

        finally:
            capture.release()


def render_video_metadata(video: VideoSource) -> None:
    """Display original video metadata."""

    st.markdown("#### Video metadata")
    st.write(f"**Filename:** {video.filename}")
    st.write(f"**Source:** {video.source_type}")

    try:
        for label, value in get_video_metadata(video).items():
            st.write(f"**{label}:** {value}")

    except (RuntimeError, OSError) as exc:
        st.warning(f"Metadata unavailable: {exc}")


def render_detection_statistics(
    result: VideoProcessingResult,
) -> None:
    """Display statistics from the generated video."""

    st.markdown("#### Detection statistics")

    st.metric("Total objects", result.total_objects)
    st.metric("Processed frames", f"{result.processed_frames:,}")

    st.metric(
        "Average inference",
        f"{result.average_inference_time_ms:.2f} ms",
    )

    st.metric(
        "Inference throughput",
        f"{result.processing_fps:.2f} FPS",
    )

    if result.class_counts:
        st.markdown("**Objects by class**")

        st.dataframe(
            [
                {"Class": name, "Count": count}
                for name, count in result.class_counts.items()
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No objects were detected.")


def render_fixed_video_preview(
    video_bytes: bytes,
    filename: str,
) -> None:
    """Render a video inside a fixed-size HTML5 video player."""

    mime_type, _ = mimetypes.guess_type(filename)
    mime_type = mime_type or "video/mp4"

    encoded_video = base64.b64encode(video_bytes).decode("ascii")

    video_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            * {{
                box-sizing: border-box;
            }}

            html, body {{
                margin: 0;
                padding: 0;
                width: 100%;
                height: 100%;
                overflow: hidden;
                background: #111318;
            }}

            .video-preview {{
                width: 100%;
                height: {VIDEO_PREVIEW_HEIGHT}px;
                display: flex;
                align-items: center;
                justify-content: center;
                overflow: hidden;
                background: #111318;
                border-radius: 10px;
            }}

            video {{
                display: block;
                width: 100%;
                height: 100%;
                max-width: 100%;
                max-height: 100%;
                object-fit: contain;
                background: #111318;
            }}
        </style>
    </head>

    <body>
        <div class="video-preview">
            <video
                controls
                playsinline
                preload="metadata"
            >
                <source
                    src="data:{mime_type};base64,{encoded_video}"
                    type="{html.escape(mime_type, quote=True)}"
                >
                Your browser does not support this video format.
            </video>
        </div>
    </body>
    </html>
    """

    components.html(
        video_html,
        height=VIDEO_PREVIEW_HEIGHT,
        scrolling=False,
    )


def render_video_page(
    settings: DashboardSettings,
    detection_service: DetectionService,
) -> None:
    """Render the video detection workspace."""

    st.subheader("Video detection")

    # ---------------------------------------------------------
    # Video inputs - MAIN WORKSPACE
    # ---------------------------------------------------------

    st.markdown("#### Video inputs")

    upload_column, url_column = st.columns([1.2, 1])

    with upload_column:
        uploaded_files = st.file_uploader(
            "Upload videos",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            accept_multiple_files=True,
            key="video_batch_upload",
        )

    with url_column:
        remote_url = st.text_input(
            "Video URL",
            placeholder="https://www.youtube.com/watch?v=...",
            key="remote_video_url",
        )

        if st.button(
            "Load URL",
            use_container_width=True,
            key="load_remote_video",
        ):
            if not remote_url.strip():
                st.warning("Enter a video URL first.")

            else:
                try:
                    with st.spinner("Retrieving remote video..."):
                        remote_video = download_remote_video(remote_url)

                    st.session_state[REMOTE_VIDEO_KEY] = remote_video
                    st.session_state[VIDEO_SELECTION_KEY] = remote_video.signature

                    st.success("Remote video is ready.")
                    st.rerun()

                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))

                except Exception:
                    logger.exception("Unexpected remote video error.")
                    st.error("Could not load the remote video.")

    # ---------------------------------------------------------
    # Build available video sources
    # ---------------------------------------------------------

    sources: dict[str, VideoSource] = {}

    for uploaded_file in uploaded_files or []:
        video_bytes = uploaded_file.getvalue()
        signature = hashlib.sha256(video_bytes).hexdigest()

        sources[signature] = VideoSource(
            signature=signature,
            filename=uploaded_file.name,
            video_bytes=video_bytes,
            source_type="Uploaded file",
        )

    remote_video = st.session_state[REMOTE_VIDEO_KEY]

    if isinstance(remote_video, VideoSource):
        sources[remote_video.signature] = remote_video

    # ---------------------------------------------------------
    # Empty state
    # ---------------------------------------------------------

    if not sources:
        st.divider()

        st.info("Upload a video or load a video URL to see its preview.")
        return

    # ---------------------------------------------------------
    # Video selection
    # ---------------------------------------------------------

    st.divider()
    st.markdown("#### Select video")

    source_signatures = list(sources.keys())

    selected_signature = cast(
        str | None,
        st.session_state.get(VIDEO_SELECTION_KEY),
    )

    if selected_signature not in sources:
        selected_signature = source_signatures[0]

    widget_signature = st.session_state.get("video_selection_widget")

    if widget_signature not in source_signatures:
        st.session_state["video_selection_widget"] = selected_signature

    selected_signature = st.selectbox(
        "Choose a video",
        options=source_signatures,
        format_func=lambda signature: sources[signature].filename,
        key="video_selection_widget",
        label_visibility="collapsed",
    )

    st.session_state[VIDEO_SELECTION_KEY] = selected_signature

    selected_video = sources[selected_signature]

    # ---------------------------------------------------------
    # Retrieve existing detection result
    # ---------------------------------------------------------

    results = cast(
        dict[str, VideoProcessingResult],
        st.session_state.get(VIDEO_RESULTS_KEY, {}),
    )

    generated_result = results.get(selected_video.signature)

    # ---------------------------------------------------------
    # Preview and metadata
    # ---------------------------------------------------------

    st.divider()

    preview_column, metadata_column = st.columns(
        [2.4, 1],
        gap="large",
    )

    with preview_column:
        st.markdown("#### Video preview")

        if generated_result is None:
            render_fixed_video_preview(
                video_bytes=selected_video.video_bytes,
                filename=selected_video.filename,
            )

        else:
            preview_mode = st.radio(
                "Preview",
                options=["Original", "Generated"],
                horizontal=True,
                key=f"video_preview_{selected_video.signature}",
            )

            if preview_mode == "Original":
                render_fixed_video_preview(
                    video_bytes=selected_video.video_bytes,
                    filename=selected_video.filename,
                )

            else:
                render_fixed_video_preview(
                    video_bytes=generated_result.video_bytes,
                    filename="generated.mp4",
                )

    with metadata_column:
        render_video_metadata(selected_video)

        if generated_result is not None:
            st.divider()
            render_detection_statistics(generated_result)

    # ---------------------------------------------------------
    # Generate bounding-box video
    # ---------------------------------------------------------

    st.divider()

    if st.button(
        "Generate bounding-box video",
        type="primary",
        use_container_width=True,
        key=f"generate_{selected_video.signature}",
    ):
        progress_bar = st.progress(
            0.0,
            text="Preparing video...",
        )

        def update_progress(progress: float) -> None:
            progress_bar.progress(
                progress,
                text=f"Processing: {progress * 100:.1f}%",
            )

        try:
            with st.spinner("Running YOLO detection on video frames..."):
                with tempfile.NamedTemporaryFile(
                    suffix=Path(selected_video.filename).suffix or ".mp4",
                ) as input_file:
                    input_file.write(selected_video.video_bytes)
                    input_file.flush()

                    generated_result = process_video(
                        input_path=Path(input_file.name),
                        detection_service=detection_service,
                        confidence=settings.confidence,
                        device=settings.device,
                        image_size=settings.image_size,
                        progress_callback=update_progress,
                    )

            results[selected_video.signature] = generated_result
            st.session_state[VIDEO_RESULTS_KEY] = results

            st.success("Bounding-box video generated successfully.")
            st.rerun()

        except (ValueError, RuntimeError, OSError) as exc:
            logger.exception("Video generation failed.")
            st.error(f"Generation failed: {exc}")

        except Exception:
            logger.exception("Unexpected video processing error.")
            st.error("An unexpected error occurred during generation.")

    # ---------------------------------------------------------
    # Download generated video
    # ---------------------------------------------------------

    if generated_result is not None:
        st.divider()

        st.download_button(
            "Download generated video",
            data=generated_result.video_bytes,
            file_name=(f"{Path(selected_video.filename).stem}_detected.mp4"),
            mime="video/mp4",
            type="primary",
            use_container_width=True,
            key=f"download_{selected_video.signature}",
        )
