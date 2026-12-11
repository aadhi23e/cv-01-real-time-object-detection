
import hashlib
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from app.models.detector import YOLODetector
from app.services.annotation_service import annotate_frame
from app.services.detection_service import DetectionService
from app.schemas.detection import DetectionResult

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"


@dataclass(frozen=True, slots=True)
class DashboardSettings:
    """Store dashboard detection settings."""

    confidence: float
    device: str
    image_size: int


@st.cache_resource(show_spinner="Loading YOLO26n model...")
def get_detection_service() -> DetectionService:
    """Create and cache the detection service."""

    detector = YOLODetector(model_path=MODEL_PATH)

    return DetectionService(detector=detector)


def decode_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR image."""

    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise ValueError("The uploaded file is not a valid supported image.")

    return image


def render_sidebar() -> DashboardSettings:
    """Render application settings and return selected values."""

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
            help="Minimum confidence required to keep a detection.",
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
            help="Choose automatic device selection, CPU, or CUDA.",
        )

        image_size = st.selectbox(
            "Image size",
            options=[320, 480, 640, 960, 1280],
            index=2,
            help=(
                "Larger image sizes can improve small-object detection "
                "but require more processing time and memory."
            ),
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


def render_metrics() -> None:
    """Display detection performance placeholders."""

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Processing FPS", "—")

    with col2:
        st.metric("Inference time", "—")

    with col3:
        st.metric("Detected objects", "—")


def render_image_workspace(
    settings: DashboardSettings,
    detection_service: DetectionService,
) -> None:
    """Render image upload and object detection workflow."""

    st.subheader("Image detection")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG.",
        key="image_upload",
    )

    if uploaded_file is None:
        st.session_state.pop("image_detection", None)
        st.info("Upload an image to begin object detection.")
        return

    image_bytes = uploaded_file.getvalue()
    signature = hashlib.sha256(image_bytes).hexdigest()

    previous_result = st.session_state.get("image_detection")

    if (
        previous_result is not None
        and previous_result["signature"] != signature
    ):
        st.session_state.pop("image_detection", None)

    if st.button(
        "Run detection",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Running YOLO object detection..."):
                original_bgr = decode_uploaded_image(image_bytes)

                result = detection_service.process_image(
                    image=original_bgr,
                    confidence=settings.confidence,
                    device=settings.device,
                    image_size=settings.image_size,
                )

                annotated_bgr = annotate_frame(
                    original_bgr,
                    result.detections,
                )

                encode_success, encoded_image = cv2.imencode(
                    ".png",
                    annotated_bgr,
                )

                if not encode_success:
                    raise RuntimeError(
                        "Could not encode the annotated image."
                    )

                st.session_state["image_detection"] = {
                    "signature": signature,
                    "filename": uploaded_file.name,
                    "original_rgb": cv2.cvtColor(
                        original_bgr,
                        cv2.COLOR_BGR2RGB,
                    ),
                    "annotated_rgb": cv2.cvtColor(
                        annotated_bgr,
                        cv2.COLOR_BGR2RGB,
                    ),
                    "annotated_png": encoded_image.tobytes(),
                    "result": result,
                    "settings": settings,
                }

            st.success("Detection completed successfully.")

        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            logger.exception("Image detection failed.")
            st.error(f"Image detection failed: {exc}")

        except Exception:
            logger.exception("Unexpected image detection error.")
            st.error("An unexpected error occurred during detection.")

    detection_data = st.session_state.get("image_detection")

    if (
        detection_data is None
        or detection_data["signature"] != signature
    ):
        return

    result: DetectionResult = detection_data["result"]
    used_settings: DashboardSettings = detection_data["settings"]

    st.divider()

    st.subheader("Detection results")

    st.caption(
        f"Settings used: {used_settings.device.upper()} · "
        f"Confidence: {used_settings.confidence:.2f} · "
        f"Image size: {used_settings.image_size}"
    )

    original_column, annotated_column = st.columns(2)

    with original_column:
        st.markdown("**Original image**")
        st.image(
            detection_data["original_rgb"],
            use_container_width=True,
        )

    with annotated_column:
        st.markdown("**Annotated image**")
        st.image(
            detection_data["annotated_rgb"],
            use_container_width=True,
        )

    st.divider()

    st.subheader("Detection statistics")

    object_count = len(result.detections)

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("Detected objects", object_count)

    with metric2:
        st.metric(
            "Inference time",
            f"{result.inference_time_ms:.2f} ms",
        )

    with metric3:
        st.metric(
            "Image resolution",
            f"{result.image_width} × {result.image_height}",
        )

    if result.detections:
        st.markdown("**Detected classes**")

        class_counts = Counter(
            detection.class_name
            for detection in result.detections
        )

        class_data = [
            {"Class": name, "Count": count}
            for name, count in sorted(class_counts.items())
        ]

        st.dataframe(
            class_data,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No objects were detected in this image.")

    output_filename = (
        f"{Path(detection_data['filename']).stem}_detected.png"
    )

    st.download_button(
        "Download annotated image",
        data=detection_data["annotated_png"],
        file_name=output_filename,
        mime="image/png",
        type="primary",
        use_container_width=True,
    )


def render_workspace(
    mode: str,
    settings: DashboardSettings,
    detection_service: DetectionService | None,
) -> None:
    """Render the selected detection workspace."""

    st.subheader("Detection workspace")

    st.caption(
        f"Device: {settings.device.upper()} · "
        f"Confidence: {settings.confidence:.2f} · "
        f"Image size: {settings.image_size}"
    )

    if mode == "Image":
        if detection_service is None:
            st.warning("Image detection is unavailable until the model loads.")
            return

        render_image_workspace(settings, detection_service)

    elif mode == "Video":
        st.info(
            "Video upload and URL processing will be implemented "
            "in M4.4 and M4.5."
        )

    elif mode == "Webcam":
        st.info(
            "Live webcam detection will be implemented in M4.6."
        )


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

    st.markdown(
        "Detect and classify objects in images and videos "
        "using a pretrained YOLO26n model."
    )

    st.divider()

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

    if detection_service is not None:
        st.success("Detection engine ready.")
    else:
        st.error(
            "The detection engine is unavailable. "
            "Check the model status in the sidebar."
        )

    st.subheader("Select detection mode")

    mode = st.radio(
        "Detection mode",
        options=["Image", "Video", "Webcam"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.divider()

    render_metrics()

    st.divider()

    render_workspace(
        mode=mode,
        settings=settings,
        detection_service=detection_service,
    )


if __name__ == "__main__":
    run_dashboard()
