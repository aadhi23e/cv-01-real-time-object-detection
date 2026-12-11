import argparse
from pathlib import Path

import cv2

from app.models.detector import YOLODetector
from app.services.detection_service import DetectionService


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test YOLO object detection on an image."
    )
    parser.add_argument("image", type=Path, help="Path to an input image")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")

    image = cv2.imread(str(args.image))

    if image is None:
        raise ValueError(f"Could not read image: {args.image}")

    detector = YOLODetector(Path("models/yolo26n.pt"))
    service = DetectionService(detector)

    result = service.process_image(
        image=image,
        confidence=args.confidence,
        device=args.device,
    )

    print(f"\nInference time: {result.inference_time_ms:.2f} ms")
    print(f"Image dimensions: {result.image_width}x{result.image_height}")
    print(f"Objects detected: {len(result.detections)}")

    for detection in result.detections:
        print(
            f"- {detection.class_name}: "
            f"{detection.confidence:.2%} "
            f"[{detection.x1:.0f}, {detection.y1:.0f}, "
            f"{detection.x2:.0f}, {detection.y2:.0f}]"
        )


if __name__ == "__main__":
    # """
    # uv run python scripts/test_detection.py /path/to/your/image.jpg
    # uv run python scripts/test_detection.py /path/to/your/image.jpg --device cuda
    # uv run python scripts/test_detection.py /path/to/your/image.jpg --device cpu

    # # use this
    # uv run python scripts/test_detection.py samples/images/image.png
    # """
    main()
