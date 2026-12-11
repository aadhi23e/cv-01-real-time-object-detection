
import cv2
import numpy as np

from app.schemas.detection import Detection


def get_class_color(class_id: int) -> tuple[int, int, int]:
    """Return a deterministic BGR color for an object class."""

    hue = (class_id * 37) % 180

    color = cv2.cvtColor(
        np.array([[[hue, 220, 255]]], dtype=np.uint8),
        cv2.COLOR_HSV2BGR,
    )[0, 0]

    return tuple(int(channel) for channel in color)


def annotate_frame(
    image: np.ndarray,
    detections: tuple[Detection, ...],
) -> np.ndarray:
    """Draw class-colored bounding boxes and labels on a frame."""

    annotated = image.copy()
    image_height, image_width = annotated.shape[:2]

    for detection in detections:
        color = get_class_color(detection.class_id)

        x1 = max(0, min(round(detection.x1), image_width - 1))
        y1 = max(0, min(round(detection.y1), image_height - 1))
        x2 = max(0, min(round(detection.x2), image_width - 1))
        y2 = max(0, min(round(detection.y2), image_height - 1))

        top_left = (x1, y1)
        bottom_right = (x2, y2)

        cv2.rectangle(
            annotated,
            top_left,
            bottom_right,
            color,
            2,
        )

        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )

        label_top = max(0, y1 - text_height - baseline - 8)

        cv2.rectangle(
            annotated,
            (x1, label_top),
            (min(x1 + text_width + 8, image_width - 1), y1),
            color,
            cv2.FILLED,
        )

        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(text_height + 2, y1 - baseline - 4)),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return annotated
