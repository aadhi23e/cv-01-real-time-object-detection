import cv2
import numpy as np

from app.schemas.detection import Detection


def annotate_frame(
    image: np.ndarray,
    detections: tuple[Detection, ...],
) -> np.ndarray:
    """Draw detection bounding boxes and labels on a frame."""

    annotated = image.copy()

    for detection in detections:
        top_left = (round(detection.x1), round(detection.y1))
        bottom_right = (round(detection.x2), round(detection.y2))

        cv2.rectangle(
            annotated,
            top_left,
            bottom_right,
            (0, 255, 0),
            2,
        )

        label = f"{detection.class_name} {detection.confidence:.2f}"

        cv2.putText(
            annotated,
            label,
            (top_left[0], max(top_left[1] - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated
