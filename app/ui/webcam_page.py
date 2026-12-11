import logging
from collections import Counter, deque
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import Any

import av
import streamlit as st
from streamlit_webrtc import WebRtcStreamerContext, webrtc_streamer

from app.schemas.detection import Detection
from app.services.annotation_service import annotate_frame
from app.services.detection_service import DetectionService
from app.ui.settings import DashboardSettings

logger = logging.getLogger(__name__)

WEBCAM_METRICS_KEY = "webcam_detection_metrics"
WEBCAM_STREAM_KEY = "webcam_detection_stream"

WEBCAM_PREVIEW_HEIGHT = 420
WEBCAM_MAX_FPS = 30
FPS_WINDOW_SIZE = 30


@dataclass(frozen=True, slots=True)
class WebcamMetricsSnapshot:
    """Represent a consistent snapshot of webcam metrics."""

    frames_processed: int
    objects_in_frame: int
    inference_time_ms: float
    camera_fps: float
    inference_fps: float
    frame_size: str
    class_counts: dict[str, int]
    error: str | None


class WebcamMetrics:
    """Store metrics shared between the WebRTC callback and Streamlit UI."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._arrival_times: deque[float] = deque(maxlen=FPS_WINDOW_SIZE)
        self._completion_times: deque[float] = deque(maxlen=FPS_WINDOW_SIZE)

        self._frames_processed = 0
        self._objects_in_frame = 0
        self._inference_time_ms = 0.0
        self._frame_size = "Unavailable"
        self._class_counts: dict[str, int] = {}
        self._error: str | None = None

    @staticmethod
    def _calculate_fps(timestamps: deque[float]) -> float:
        """Calculate FPS over the available rolling time window."""

        if len(timestamps) < 2:
            return 0.0

        elapsed = timestamps[-1] - timestamps[0]

        if elapsed <= 0:
            return 0.0

        return (len(timestamps) - 1) / elapsed

    def update(
        self,
        detections: tuple[Detection, ...],
        inference_time_ms: float,
        arrival_time: float,
        frame_width: int,
        frame_height: int,
    ) -> None:
        """Update metrics after processing a camera frame."""

        completion_time = perf_counter()

        with self._lock:
            self._arrival_times.append(arrival_time)
            self._completion_times.append(completion_time)

            self._frames_processed += 1
            self._objects_in_frame = len(detections)
            self._inference_time_ms = inference_time_ms
            self._frame_size = f"{frame_width} × {frame_height}"

            self._class_counts = dict(
                Counter(detection.class_name for detection in detections)
            )

    def record_error(self, message: str) -> None:
        """Record a frame-processing error."""

        with self._lock:
            if self._error is None:
                self._error = message

    def has_error(self) -> bool:
        """Return whether frame processing has failed."""

        with self._lock:
            return self._error is not None

    def reset(self) -> None:
        """Reset metrics when the camera stream ends."""

        with self._lock:
            self._arrival_times.clear()
            self._completion_times.clear()

            self._frames_processed = 0
            self._objects_in_frame = 0
            self._inference_time_ms = 0.0
            self._frame_size = "Unavailable"
            self._class_counts.clear()
            self._error = None

    def snapshot(self) -> WebcamMetricsSnapshot:
        """Return a thread-safe snapshot of webcam metrics."""

        with self._lock:
            return WebcamMetricsSnapshot(
                frames_processed=self._frames_processed,
                objects_in_frame=self._objects_in_frame,
                inference_time_ms=self._inference_time_ms,
                camera_fps=self._calculate_fps(self._arrival_times),
                inference_fps=self._calculate_fps(self._completion_times),
                frame_size=self._frame_size,
                class_counts=self._class_counts.copy(),
                error=self._error,
            )


def render_metrics_content(metrics: WebcamMetrics) -> None:
    """Render webcam performance and detection statistics."""

    snapshot = metrics.snapshot()

    fps_columns = st.columns(2)

    fps_columns[0].metric(
        "Camera FPS",
        f"{snapshot.camera_fps:.1f}",
        help="Rate at which camera frames reach the Python callback.",
    )

    fps_columns[1].metric(
        "Inference FPS",
        f"{snapshot.inference_fps:.1f}",
        help="Rate at which annotated frames are completed.",
    )

    detection_columns = st.columns(3)

    detection_columns[0].metric(
        "Objects in current frame",
        snapshot.objects_in_frame,
    )

    detection_columns[1].metric(
        "Inference latency",
        f"{snapshot.inference_time_ms:.1f} ms",
    )

    detection_columns[2].metric(
        "Frames processed",
        f"{snapshot.frames_processed:,}",
    )

    st.caption(f"Camera resolution: {snapshot.frame_size}")

    if snapshot.class_counts:
        st.markdown("**Detected objects by class — current frame**")

        st.dataframe(
            [
                {"Class": name, "Count": count}
                for name, count in sorted(snapshot.class_counts.items())
            ],
            use_container_width=True,
            hide_index=True,
        )
    elif snapshot.frames_processed > 0:
        st.caption("No objects detected in the current frame.")


@st.fragment(run_every="1s")
def render_live_metrics(metrics: WebcamMetrics) -> None:
    """Refresh webcam statistics independently of the main page."""

    render_metrics_content(metrics)


def render_webcam_page(
    settings: DashboardSettings,
    detection_service: DetectionService,
) -> None:
    """Render the live webcam detection workspace."""

    st.subheader("Live webcam detection")
    st.caption(
        "Detect and track objects in real time using your integrated "
        "or external webcam."
    )

    metrics = st.session_state.get(WEBCAM_METRICS_KEY)

    if not isinstance(metrics, WebcamMetrics):
        metrics = WebcamMetrics()
        st.session_state[WEBCAM_METRICS_KEY] = metrics

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        """Run object detection on an incoming webcam frame."""

        if metrics.has_error():
            return frame

        arrival_time = perf_counter()

        try:
            image = frame.to_ndarray(format="bgr24")

            result = detection_service.process_image(
                image=image,
                confidence=settings.confidence,
                device=settings.device,
                image_size=settings.image_size,
            )

            annotated_image = annotate_frame(
                image,
                result.detections,
            )

            metrics.update(
                detections=result.detections,
                inference_time_ms=result.inference_time_ms,
                arrival_time=arrival_time,
                frame_width=image.shape[1],
                frame_height=image.shape[0],
            )

            return av.VideoFrame.from_ndarray(
                annotated_image,
                format="bgr24",
            )

        except Exception:
            logger.exception("Webcam frame processing failed.")

            metrics.record_error(
                "Frame processing failed. Stop and restart the camera. "
                "Check the application logs for details."
            )

            return frame

    # ---------------------------------------------------------
    # Camera preview
    # ---------------------------------------------------------

    st.markdown("#### Camera preview")

    st.caption(
        "Start the camera and allow browser permission. "
        "Use the camera selector in the video controls to switch devices."
    )

    with st.container(border=True):
        try:
            context: WebRtcStreamerContext[Any, Any] = webrtc_streamer(
                key=WEBCAM_STREAM_KEY,
                video_frame_callback=video_frame_callback,
                media_stream_constraints={
                    "video": {
                        "frameRate": {
                            "ideal": WEBCAM_MAX_FPS,
                            "max": WEBCAM_MAX_FPS,
                        },
                    },
                    "audio": False,
                },
                video_html_attrs={
                    "style": {
                        "width": "100%",
                        "height": f"{WEBCAM_PREVIEW_HEIGHT}px",
                        "maxHeight": f"{WEBCAM_PREVIEW_HEIGHT}px",
                        "objectFit": "contain",
                        "backgroundColor": "#111318",
                        "borderRadius": "10px",
                        "display": "block",
                    },
                    "controls": False,
                    "autoPlay": True,
                    "muted": True,
                    "playsInline": True,
                },
                on_video_ended=metrics.reset,
                media_toggle_controls=True,
            )

        except Exception:
            logger.exception("Could not initialize the webcam component.")

            st.error(
                "The camera interface could not be initialized. "
                "Refresh the page and try again."
            )
            return

    # ---------------------------------------------------------
    # Stream status
    # ---------------------------------------------------------

    st.divider()
    st.markdown("#### Detection performance")

    if context.state.playing:
        st.success("Camera connected · Live detection active")

        render_live_metrics(metrics)

    else:
        st.info("Camera stopped. Select START in the preview to begin detection.")

        render_metrics_content(metrics)

    snapshot = metrics.snapshot()

    if snapshot.error is not None:
        st.error(snapshot.error)

    # ---------------------------------------------------------
    # Camera and privacy information
    # ---------------------------------------------------------

    with st.expander("Camera settings and privacy"):
        st.markdown(
            """
            **Camera access**
            - Browser permission is required before camera access.
            - Integrated and external cameras are supported when exposed
              by your browser.
            - Use the camera selector in the preview controls to switch
              between available devices.

            **Privacy**
            - Only video access is requested; microphone access is disabled.
            - Frames are processed by the local Python detection service.
            - No external inference API is configured.
            - Select STOP to end camera streaming.

            **Performance**
            - The requested camera frame rate is capped at 30 FPS.
            - Actual camera and inference FPS depend on hardware,
              resolution, and model processing speed.
            """
        )
