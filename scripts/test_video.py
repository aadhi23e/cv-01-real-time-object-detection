import argparse
from pathlib import Path
from time import perf_counter

import cv2

from app.models.detector import YOLODetector
from app.services.annotation_service import annotate_frame
from app.services.detection_service import DetectionService
from app.services.video_service import VideoService


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO object detection on a video."
    )

    parser.add_argument(
        "video",
        type=Path,
        help="Path to the input video",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the processed output video",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
    )

    args = parser.parse_args()

    if not args.video.is_file():
        raise FileNotFoundError(f"Video not found: {args.video}")

    output_path = args.output or Path("runs/output") / f"{args.video.stem}_detected.mp4"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(Path("models/yolo26n.pt"))
    detection_service = DetectionService(detector)

    frames_processed = 0
    total_inference_time_ms = 0.0
    processing_start = perf_counter()

    with VideoService(args.video) as video:
        print(f"Input video: {args.video}")
        print(f"Resolution: {video.width}x{video.height}")
        print(f"Source FPS: {video.fps:.2f}")
        print(f"Reported frames: {video.frame_count}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            video.fps,
            (video.width, video.height),
        )

        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not create output video: {output_path}")

        try:
            while True:
                frame = video.read_frame()

                if frame is None:
                    break

                result = detection_service.process_image(
                    image=frame,
                    confidence=args.confidence,
                    device=args.device,
                )

                annotated_frame = annotate_frame(
                    frame,
                    result.detections,
                )

                writer.write(annotated_frame)

                frames_processed += 1
                total_inference_time_ms += result.inference_time_ms

                if frames_processed % 30 == 0:
                    print(
                        f"Processed {frames_processed} frames | "
                        f"Inference: {result.inference_time_ms:.2f} ms | "
                        f"Objects: {len(result.detections)}"
                    )

        finally:
            writer.release()

    total_processing_time = perf_counter() - processing_start

    average_inference_time = (
        total_inference_time_ms / frames_processed if frames_processed else 0.0
    )

    processing_fps = (
        frames_processed / total_processing_time if total_processing_time > 0 else 0.0
    )

    print("\nProcessing completed")
    print("---------------------")
    print(f"Frames processed: {frames_processed}")
    print(f"Average inference time: {average_inference_time:.2f} ms")
    print(f"Processing FPS: {processing_fps:.2f}")
    print(f"Output video: {output_path.resolve()}")


if __name__ == "__main__":
    # """
    # uv run python scripts/test_video.py samples/test_video.mp4
    # uv run python scripts/test_video.py samples/test_video.mp4 --device cuda
    # uv run python scripts/test_video.py samples/test_video.mp4 --device cpu

    # uv run python scripts/test_video.py \
    # samples/test_video.mp4 --output runs/output/result.mp4
    # """
    main()
