import numpy as np
import streamlit as st
from PIL import Image


def fit_preview(image: np.ndarray) -> Image.Image:
    """Scale an image to fit the dashboard without changing its ratio."""

    preview = Image.fromarray(image)
    preview.thumbnail((720, 360), Image.Resampling.LANCZOS)
    return preview


def render_image_comparison(
    original_rgb: np.ndarray,
    annotated_rgb: np.ndarray | None,
    download_data: bytes | None,
    download_filename: str,
) -> None:
    """Display original and annotated images side by side."""

    original_column, output_column = st.columns(2, gap="medium")

    with original_column:
        st.markdown("#### Original image")
        st.image(
            fit_preview(original_rgb),
            use_container_width=True,
        )

    with output_column:
        st.markdown("#### Detection output")

        if annotated_rgb is None:
            st.info("Run detection to view the annotated image.")
        else:
            st.image(
                fit_preview(annotated_rgb),
                use_container_width=True,
            )

            if download_data is not None:
                st.download_button(
                    "Download annotated image",
                    data=download_data,
                    file_name=download_filename,
                    mime="image/png",
                    type="primary",
                    use_container_width=True,
                    key=f"download_{download_filename}",
                )
