# CV-01 — Real-Time Object Detection

A lightweight computer vision application for detecting and labeling objects in videos and webcam streams using OpenCV and pretrained YOLO26.

## Overview

CV-01 demonstrates a complete object detection pipeline using modern Python tools and a clean, maintainable architecture.

### Features

- Real-time object detection.
- YOLO26n pretrained model.
- Video file processing.
- Webcam input (where supported).
- Bounding boxes and confidence scores.
- CPU and NVIDIA CUDA inference.
- FPS and inference statistics.
- Interactive Streamlit dashboard.

## Technology Stack

- Python 3.14
- OpenCV
- Ultralytics YOLO26
- PyTorch
- CUDA
- NumPy
- Streamlit
- uv
- Hatchling
- pytest
- pytest-cov
- Ruff
- mypy

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- WSL 2 Ubuntu or a compatible Linux environment
- NVIDIA GPU and compatible driver for CUDA acceleration (optional)
- Internet access for initial dependency and model downloads

CPU inference is supported as a fallback.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/aadhi23e/cv-01-real-time-object-detection.git
cd cv-01-real-time-object-detection
```

### 2. Create the virtual environment

```bash
uv venv --python 3.14
```

### 3. Install dependencies

```bash
uv sync --locked
```

This installs the project dependencies and development tools from the lockfile.

### 4. Download the YOLO26n model

The pretrained weights are not included in the Git repository.

Run:

```bash
uv run python scripts/model_download.py
```

The model should be available at:

```text
models/
└── yolo26n.pt
```

Model weights are kept locally and excluded from Git.

## GPU Verification

Check whether PyTorch can access CUDA:

```bash
uv run python -c "
import torch

print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())

if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"
```

If CUDA is unavailable, the application can use CPU inference.

## Run the Application

```bash
uv run streamlit run app/main.py
```

Open the application:

http://localhost:8501

## Development Commands

Format:

```bash
uv run ruff format .
```

Lint:

```bash
uv run ruff check .
```

Type checking:

```bash
uv run mypy app
```

Tests:

```bash
uv run pytest -v
```

Coverage:

```bash
uv run pytest --cov=app --cov-report=term-missing
```

## Architecture

The application follows a lightweight layered architecture.

```text
Streamlit UI
     |
Application Services
     |
  +-- Video Service
  |
  +-- Detection Service
          |
       Detector
          |
     YOLO26 / PyTorch
          |
        CUDA
```

## Project Structure

```text
app/
├── core/
├── models/
├── schemas/
├── services/
├── ui/
└── main.py

tests/
scripts/
models/
sample_videos/
docs/
```

## Scope — v0.1.0

### Included

- Pretrained object detection.
- Video processing.
- Webcam support where available.
- Detection visualization.
- Performance statistics.
- Interactive UI.

### Not Included

- Model training.
- Object tracking.
- Persistent object counting.
- Multiple camera streams.
- Database.
- REST API.
- Cloud deployment.

## Development Plan

See [docs/plan.md](docs/plan.md).

## Project Status

See [Summary.md](Summary.md).

## License

This project is intended as an educational and portfolio project.

The Ultralytics package and pretrained model weights have their own licensing terms. Review the applicable license before redistribution or commercial use.