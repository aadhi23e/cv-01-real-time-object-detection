from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from app.schemas.detection import DetectionResult


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Store original uploaded image metadata."""

    filename: str
    image_format: str
    width: int
    height: int
    file_size: int


def format_file_size(size_bytes: int) -> str:
    """Format file size into a readable unit."""

    if size_bytes < 1024:
        return f"{size_bytes} B"

    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"

    return f"{size_bytes / (1024 * 1024):.2f} MB"


def render_original_metadata(metadata: ImageMetadata) -> None:
    """Display metadata of the uploaded image."""

    st.markdown("**Original image metadata**")
    st.write(f"**Filename:** {metadata.filename}")
    st.write(f"**Format:** {metadata.image_format}")
    st.write(f"**Resolution:** {metadata.width} × {metadata.height}")
    st.write(f"**File size:** {format_file_size(metadata.file_size)}")


def render_detection_metadata(
    result: DetectionResult | None,
) -> None:
    """Display detection information for the selected image."""

    st.markdown("**Detection metadata**")

    if result is None:
        st.info("Run detection to view object statistics.")
        return

    object_count = len(result.detections)

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric("Total objects", object_count)

    with metric2:
        st.metric(
            "Inference time",
            f"{result.inference_time_ms:.2f} ms",
        )

    if not result.detections:
        st.info("No objects detected.")
        return

    class_counts = Counter(detection.class_name for detection in result.detections)

    st.markdown("**Objects by class**")

    class_data = [
        {"Class": name, "Count": count} for name, count in sorted(class_counts.items())
    ]

    st.dataframe(
        class_data,
        use_container_width=True,
        hide_index=True,
    )

    average_confidence = (
        sum(item.confidence for item in result.detections) / object_count
    )

    st.metric(
        "Average confidence",
        f"{average_confidence * 100:.1f}%",
    )

    st.markdown("**Bounding-box details**")

    bounding_box_data = [
        {
            "Class": item.class_name,
            "Confidence": round(item.confidence, 3),
            "X1": round(item.x1, 1),
            "Y1": round(item.y1, 1),
            "X2": round(item.x2, 1),
            "Y2": round(item.y2, 1),
        }
        for item in result.detections
    ]

    st.dataframe(
        bounding_box_data,
        use_container_width=True,
        hide_index=True,
    )


def render_overall_statistics(
    results: Sequence[DetectionResult],
) -> None:
    """Display statistics aggregated across processed images."""

    st.divider()
    st.subheader("Overall detection statistics")

    if not results:
        st.info("Process images to generate overall statistics.")
        return

    total_images = len(results)
    total_objects = sum(len(result.detections) for result in results)

    average_inference_time = (
        sum(result.inference_time_ms for result in results) / total_images
    )

    class_counts: Counter[str] = Counter()

    for result in results:
        class_counts.update(detection.class_name for detection in result.detections)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Images processed", total_images)

    with col2:
        st.metric("Total objects", total_objects)

    with col3:
        st.metric(
            "Average inference",
            f"{average_inference_time:.2f} ms",
        )

    with col4:
        st.metric("Unique classes", len(class_counts))

    if class_counts:
        st.markdown("**Overall class distribution**")

        class_data = [
            {"Class": name, "Count": count}
            for name, count in class_counts.most_common()
        ]

        st.dataframe(
            class_data,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No objects were detected in the processed images.")
