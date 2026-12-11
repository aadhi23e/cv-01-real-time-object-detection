
from pathlib import Path
from urllib.request import urlretrieve

import cv2

BASE_URL = "https://raw.githubusercontent.com"

VIDEO_FILES = {
    "landscape-1080p.mp4": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-landscape-1080p.mp4"
    ),
    "landscape-720p.mp4": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-landscape-720p.mp4"
    ),
    "landscape-480p.mp4": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-landscape-480p.mp4"
    ),
    "landscape-720p.webm": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-landscape-720p.webm"
    ),
    "landscape-720p.mov": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-landscape-720p.mov"
    ),
    "portrait-1080p.mp4": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-portrait-1080p.mp4"
    ),
    "portrait-720p.mp4": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-portrait-720p.mp4"
    ),
    "portrait-480p.mp4": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-portrait-480p.mp4"
    ),
    "portrait-720p.webm": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-portrait-720p.webm"
    ),
    "portrait-720p.mov": (
        "vibeappspro/dummy-data/main/videos/"
        "sample-video-portrait-720p.mov"
    ),
}

IMAGE_FILES = {
    "bus.jpg": "https://ultralytics.com/images/bus.jpg",
    "zidane.jpg": "https://ultralytics.com/images/zidane.jpg",
    "fruits.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/fruits.jpg",
    "baboon.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/baboon.jpg",
    "board.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/board.jpg",
    "building.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/building.jpg",
    "aloe.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/aloeL.jpg",
    "aero.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/aero1.jpg",
    "left01.jpg": f"{BASE_URL}/opencv/opencv/4.x/samples/data/left01.jpg",
    "chicky.png": f"{BASE_URL}/opencv/opencv/4.x/samples/data/chicky_512.png",
}

ROOT = Path("samples")
VIDEO_DIR = ROOT / "videos"
IMAGE_DIR = ROOT / "images"


def download_file(url: str, destination: Path) -> bool:
    """Download a file if it does not already exist."""

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already exists: {destination.name}")
        return True

    temporary_path = destination.with_suffix(
        destination.suffix + ".part"
    )

    try:
        print(f"Downloading: {destination.name}")

        urlretrieve(url, temporary_path)

        if not temporary_path.exists() or temporary_path.stat().st_size == 0:
            raise RuntimeError("Downloaded file is empty.")

        temporary_path.replace(destination)
        return True

    except Exception as exc:
        print(f"Failed: {destination.name} ({exc})")
        return False

    finally:
        temporary_path.unlink(missing_ok=True)


def validate_video(path: Path) -> bool:
    """Check whether OpenCV can open and read a video."""

    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            return False

        success, _ = capture.read()
        return success

    finally:
        capture.release()


def validate_image(path: Path) -> bool:
    """Check whether OpenCV can decode an image."""

    image = cv2.imread(str(path))
    return image is not None and image.size > 0


def download_videos() -> tuple[int, int]:
    """Download and validate the video collection."""

    successful = 0

    for filename, relative_url in VIDEO_FILES.items():
        destination = VIDEO_DIR / filename
        url = f"{BASE_URL}/{relative_url}"

        if download_file(url, destination) and validate_video(destination):
            print(f"Validated video: {filename}")
            successful += 1
        else:
            print(f"Video validation failed: {filename}")

    return successful, len(VIDEO_FILES)


def download_images() -> tuple[int, int]:
    """Download and validate the image collection."""

    successful = 0

    for filename, url in IMAGE_FILES.items():
        destination = IMAGE_DIR / filename

        if download_file(url, destination) and validate_image(destination):
            print(f"Validated image: {filename}")
            successful += 1
        else:
            print(f"Image validation failed: {filename}")

    return successful, len(IMAGE_FILES)


def main() -> None:
    """Download the complete sample media collection."""

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDownloading sample videos...")
    videos_ok, videos_total = download_videos()

    print("\nDownloading sample images...")
    images_ok, images_total = download_images()

    print("\nDataset download summary")
    print("------------------------")
    print(f"Videos: {videos_ok}/{videos_total}")
    print(f"Images: {images_ok}/{images_total}")
    print(f"Dataset location: {ROOT.resolve()}")

    if videos_ok != videos_total or images_ok != images_total:
        print("\nSome files could not be downloaded or validated.")
    else:
        print("\nSample dataset is ready!")


if __name__ == "__main__":
    main()

    # uv run python scripts/download_sample_video.py
