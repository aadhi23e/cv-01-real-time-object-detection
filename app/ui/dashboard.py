import logging
from pathlib import Path

import streamlit as st
import torch

from app.models.detector import YOLODetector
from app.services.detection_service import DetectionService
from app.ui.image_page import render_image_page
from app.ui.settings import DashboardSettings
from app.ui.video_page import render_video_page
from app.ui.webcam_page import render_webcam_page

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"


@st.cache_resource(show_spinner="Loading YOLO26n model...")
def get_detection_service() -> DetectionService:
    """Create and cache the detection service."""

    detector = YOLODetector(model_path=MODEL_PATH)
    return DetectionService(detector=detector)


def render_sidebar() -> DashboardSettings:
    """Render shared application settings."""

    with st.sidebar:
        st.title("VISION LAB")
        st.caption("Real-Time Object Detection")
        st.divider()

        st.subheader("Detection settings")

        confidence = st.slider(
            "Confidence threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
        )

        device_options = {
            "Auto": "auto",
            "CPU": "cpu",
        }

        if torch.cuda.is_available():
            device_options["CUDA"] = "cuda"

        selected_device = st.selectbox(
            "Inference device",
            options=list(device_options.keys()),
            index=0,
        )

        image_size = st.selectbox(
            "Image size",
            options=[320, 480, 640, 960, 1280],
            index=2,
        )

        st.divider()
        st.caption("YOLO26n · OpenCV · PyTorch")
        st.caption("CV-01 · Version 0.1.0")

    return DashboardSettings(
        confidence=confidence,
        device=device_options[selected_device],
        image_size=image_size,
    )


def render_model_status(
    model_loaded: bool,
    model_error: str | None = None,
) -> None:
    """Display model and hardware availability."""

    with st.sidebar:
        st.divider()
        st.subheader("Model status")

        if MODEL_PATH.is_file():
            st.success("Model weights available")
        else:
            st.error("Model weights not found")

        if model_loaded:
            st.success("YOLO26n loaded")
        elif model_error:
            st.error("Model initialization failed")
            st.caption(model_error)
        else:
            st.warning("Model not initialized")

        if torch.cuda.is_available():
            st.success("CUDA available")
            st.caption(torch.cuda.get_device_name(0))
        else:
            st.warning("CUDA unavailable")
            st.caption("CPU inference is available.")


def run_dashboard() -> None:
    """Run the Streamlit dashboard."""

    st.set_page_config(
        page_title="Vision Lab | Object Detection",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    settings = render_sidebar()

    st.title("Real-Time Object Detection")
    st.caption(
        "A computer vision workspace for image, video, and live object detection."
    )

    detection_service: DetectionService | None = None
    model_error: str | None = None

    try:
        detection_service = get_detection_service()
    except Exception as exc:
        logger.exception("Failed to initialize the detection engine.")
        model_error = str(exc)

    render_model_status(
        model_loaded=detection_service is not None,
        model_error=model_error,
    )

    if detection_service is None:
        st.error(
            "The detection engine is unavailable. "
            "Check the model status in the sidebar."
        )

    st.divider()

    mode = st.radio(
        "Workspace",
        options=["Image", "Video", "Webcam"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.divider()

    if mode == "Image":
        if detection_service is not None:
            render_image_page(settings, detection_service)
        else:
            st.warning("Image detection is currently unavailable.")

    elif mode == "Video":
        if detection_service is not None:
            render_video_page(settings, detection_service)
        else:
            st.warning("Video detection is currently unavailable.")

    elif mode == "Webcam":
        if detection_service is not None:
            render_webcam_page(settings, detection_service)
        else:
            st.warning("Webcam detection is currently unavailable.")


if __name__ == "__main__":
    run_dashboard()
