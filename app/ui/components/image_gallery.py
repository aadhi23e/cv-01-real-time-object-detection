from collections.abc import Sequence
from typing import cast

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

GalleryItem = tuple[str, str, np.ndarray]

SELECTED_KEY = "selected_image_signature"


def select_image(signature: str) -> None:
    """Update the selected image before the next Streamlit render."""

    st.session_state[SELECTED_KEY] = signature


def create_thumbnail(image: np.ndarray) -> Image.Image:
    """Create a consistently sized thumbnail without stretching."""

    pil_image = Image.fromarray(image)

    return ImageOps.fit(
        pil_image,
        (220, 150),
        method=Image.Resampling.LANCZOS,
    )


def render_image_gallery(
    images: Sequence[GalleryItem],
    selected_signature: str,
) -> str:
    """Render a compact gallery and return the selected image signature."""

    if not images:
        return selected_signature

    st.markdown("#### Uploaded images")

    visible_images = images[:6]
    columns = st.columns(6, gap="small")

    for index, (signature, filename, preview) in enumerate(visible_images):
        with columns[index]:
            is_selected = signature == st.session_state.get(
                SELECTED_KEY,
                selected_signature,
            )

            thumbnail = create_thumbnail(preview)

            st.image(
                thumbnail,
                use_container_width=True,
            )

            st.button(
                filename,
                key=f"gallery_{signature}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
                on_click=select_image,
                args=(signature,),
            )

    remaining = len(images) - len(visible_images)

    if remaining > 0:
        st.caption(f"+{remaining} more images")

        with st.expander(f"View all {len(images)} images"):
            extra_columns = st.columns(6, gap="small")

            for index, (signature, filename, preview) in enumerate(images[6:]):
                with extra_columns[index % 6]:
                    is_selected = signature == st.session_state.get(
                        SELECTED_KEY,
                        selected_signature,
                    )

                    st.image(
                        create_thumbnail(preview),
                        use_container_width=True,
                    )

                    st.button(
                        filename,
                        key=f"gallery_extra_{signature}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                        on_click=select_image,
                        args=(signature,),
                    )

    return cast(
        str,
        st.session_state.get(SELECTED_KEY, selected_signature),
    )
