import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
import streamlit as st

from app.schemas.detection import DetectionResult
from app.services.annotation_service import annotate_frame
from app.services.detection_service import DetectionService
from app.ui.components.image_comparison import render_image_comparison
from app.ui.components.image_gallery import (
    GalleryItem,
    render_image_gallery,
)
from app.ui.components.metadata_panel import (
    ImageMetadata,
    render_detection_metadata,
    render_original_metadata,
    render_overall_statistics,
)
from app.ui.settings import DashboardSettings

logger = logging.getLogger(__name__)

RESULTS_KEY = "image_batch_results"
SELECTED_KEY = "selected_image_signature"


class UploadedFileLike(Protocol):
    """Describe the uploaded file interface used by this page."""

    name: str

    def getvalue(self) -> bytes:
        """Return the uploaded file contents."""


@dataclass(frozen=True, slots=True)
class UploadedImage:
    """Represent an uploaded image and its decoded preview."""

    signature: str
    filename: str
    image_bytes: bytes
    original_bgr: np.ndarray
    original_rgb: np.ndarray
    metadata: ImageMetadata


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    """Store the output and result for a processed image."""

    filename: str
    annotated_rgb: np.ndarray
    annotated_png: bytes
    result: DetectionResult
    settings: DashboardSettings


def decode_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR image."""

    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise ValueError("The uploaded file is not a valid supported image.")

    return image


def load_uploaded_images(
    uploaded_files: Sequence[UploadedFileLike],
) -> list[UploadedImage]:
    """Decode uploaded files and build image metadata."""

    images: list[UploadedImage] = []

    for uploaded_file in uploaded_files:
        image_bytes = uploaded_file.getvalue()
        signature = hashlib.sha256(image_bytes).hexdigest()

        try:
            original_bgr = decode_uploaded_image(image_bytes)
        except (ValueError, cv2.error) as exc:
            logger.warning(
                "Skipping invalid uploaded image %s: %s",
                uploaded_file.name,
                exc,
            )
            continue

        height, width = original_bgr.shape[:2]

        original_rgb = cv2.cvtColor(
            original_bgr,
            cv2.COLOR_BGR2RGB,
        )

        metadata = ImageMetadata(
            filename=uploaded_file.name,
            image_format=Path(uploaded_file.name).suffix.upper().lstrip("."),
            width=width,
            height=height,
            file_size=len(image_bytes),
        )

        images.append(
            UploadedImage(
                signature=signature,
                filename=uploaded_file.name,
                image_bytes=image_bytes,
                original_bgr=original_bgr,
                original_rgb=original_rgb,
                metadata=metadata,
            )
        )

    return images


def process_image_batch(
    images: list[UploadedImage],
    settings: DashboardSettings,
    detection_service: DetectionService,
) -> dict[str, ProcessedImage]:
    """Run detection on all uploaded images."""

    processed: dict[str, ProcessedImage] = {}

    progress = st.progress(0.0, text="Preparing image batch...")

    for index, uploaded_image in enumerate(images):
        try:
            result = detection_service.process_image(
                image=uploaded_image.original_bgr,
                confidence=settings.confidence,
                device=settings.device,
                image_size=settings.image_size,
            )

            annotated_bgr = annotate_frame(
                uploaded_image.original_bgr,
                result.detections,
            )

            encode_success, encoded_image = cv2.imencode(
                ".png",
                annotated_bgr,
            )

            if not encode_success:
                raise RuntimeError("Could not encode the annotated image.")

            annotated_rgb = cv2.cvtColor(
                annotated_bgr,
                cv2.COLOR_BGR2RGB,
            )

            processed[uploaded_image.signature] = ProcessedImage(
                filename=uploaded_image.filename,
                annotated_rgb=annotated_rgb,
                annotated_png=encoded_image.tobytes(),
                result=result,
                settings=settings,
            )

        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            logger.exception(
                "Detection failed for image %s.",
                uploaded_image.filename,
            )
            st.error(f"{uploaded_image.filename}: {exc}")

        except Exception:
            logger.exception(
                "Unexpected detection error for %s.",
                uploaded_image.filename,
            )
            st.error(f"Unexpected error processing {uploaded_image.filename}.")

        progress.progress(
            (index + 1) / len(images),
            text=f"Processed {index + 1} of {len(images)} images",
        )

    progress.empty()
    return processed


def render_image_page(
    settings: DashboardSettings,
    detection_service: DetectionService,
) -> None:
    """Render the complete multi-image detection workspace."""

    st.subheader("Image detection")

    st.markdown(
        """
        <style>
        /* Keep the upload control compact; the gallery shows uploaded files. */
        [data-testid="stFileUploader"] section {
            padding: 0.35rem 0.6rem;
            min-height: 0;
        }

        [data-testid="stFileUploaderFile"] {
            display: none;
        }

        [data-testid="stFileUploaderDropzoneInstructions"] {
            font-size: 0.8rem;
        }

        [data-testid="stFileUploaderDropzone"] {
            min-height: 58px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="You can select multiple JPG, JPEG, or PNG images.",
        key="image_batch_upload",
    )

    if not uploaded_files:
        st.session_state[RESULTS_KEY] = {}
        st.session_state.pop(SELECTED_KEY, None)

        st.info("Upload one or more images to start.")
        return

    images = load_uploaded_images(uploaded_files)

    if not images:
        st.warning("No valid images could be loaded.")
        return

    current_signatures = {image.signature for image in images}

    stored_results = cast(
        dict[str, ProcessedImage],
        st.session_state.get(RESULTS_KEY, {}),
    )

    # Remove results belonging to images no longer uploaded.
    stored_results = {
        signature: result
        for signature, result in stored_results.items()
        if signature in current_signatures
    }

    st.session_state[RESULTS_KEY] = stored_results

    selected_signature = cast(
        str | None,
        st.session_state.get(SELECTED_KEY),
    )

    if selected_signature not in current_signatures:
        selected_signature = images[0].signature

    st.session_state[SELECTED_KEY] = selected_signature

    gallery_items: list[GalleryItem] = [
        (
            image.signature,
            image.filename,
            image.original_rgb,
        )
        for image in images
    ]

    selected_signature = render_image_gallery(
        images=gallery_items,
        selected_signature=selected_signature,
    )

    st.session_state[SELECTED_KEY] = selected_signature

    selected_image = next(
        image for image in images if image.signature == selected_signature
    )

    selected_result = stored_results.get(selected_signature)

    st.divider()
    st.subheader("Image comparison")

    if selected_result is None:
        annotated_rgb = None
        download_data = None
    else:
        annotated_rgb = selected_result.annotated_rgb
        download_data = selected_result.annotated_png

    output_filename = f"{Path(selected_image.filename).stem}_detected.png"

    render_image_comparison(
        original_rgb=selected_image.original_rgb,
        annotated_rgb=annotated_rgb,
        download_data=download_data,
        download_filename=output_filename,
    )

    st.divider()

    original_column, detection_column = st.columns(2, gap="medium")

    with original_column:
        render_original_metadata(selected_image.metadata)

    with detection_column:
        render_detection_metadata(selected_result.result if selected_result else None)

    st.divider()

    if len(stored_results) < len(images):
        st.caption(f"{len(stored_results)} of {len(images)} images processed.")

    if st.button(
        "Run detection on all images",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Running object detection on image batch..."):
            new_results = process_image_batch(
                images=images,
                settings=settings,
                detection_service=detection_service,
            )

        stored_results.update(new_results)
        st.session_state[RESULTS_KEY] = stored_results

        if new_results:
            st.success(f"Successfully processed {len(new_results)} images.")
        else:
            st.warning("No images were processed successfully.")

        st.rerun()

    if stored_results:
        if st.button(
            "Clear detection results",
            use_container_width=True,
        ):
            st.session_state[RESULTS_KEY] = {}
            st.rerun()

    successful_results = [result.result for result in stored_results.values()]

    render_overall_statistics(successful_results)
