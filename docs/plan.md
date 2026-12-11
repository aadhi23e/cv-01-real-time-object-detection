# CV-01 — Real-Time Object Detection

**Version:** 0.1.0  
**Status:** In Development  
**Difficulty:** Easy  
**Category:** Computer Vision  
**Estimated Development Time:** 2–3.5 hours

---

## 1. Project Overview

CV-01 is a lightweight real-time object detection application
built using OpenCV and pretrained YOLO models.

The application detects and labels objects from uploaded
video files and webcam streams.

It uses YOLO26n for object detection, OpenCV for video
processing, PyTorch for inference, and Streamlit for the UI.

### Objective

Demonstrate practical knowledge of:

- Computer vision fundamentals.
- Image and video processing.
- Pretrained object detection models.
- Real-time inference.
- GPU acceleration.
- Clean Python architecture.
- Software engineering principles.

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Primary language |
| uv | Dependency management |
| OpenCV | Video capture and processing |
| Ultralytics YOLO26n | Object detection |
| PyTorch | Model inference |
| CUDA | GPU acceleration |
| NumPy | Array operations |
| Streamlit | User interface |
| pytest | Testing |
| pytest-cov | Test coverage |
| Ruff | Formatting and linting |
| mypy | Static type checking |

---

## 3. Model

**Model:** YOLO26n  
**Type:** Pretrained object detection model  
**Dataset:** COCO pretrained weights

The model identifies common object categories such as:

- Person
- Car
- Bicycle
- Bus
- Bottle
- Chair
- Laptop
- Dog
- Cat

No custom training is included in v0.1.0.

---

## 4. Architecture

The application follows a lightweight layered architecture.

### Presentation Layer

- Streamlit dashboard
- Input controls
- Detection display
- Statistics

### Application Layer

- Detection orchestration
- Processing workflow
- Input coordination

### Service Layer

- Video service
- Detection service

### Model Layer

- Detector implementation
- YOLO model loading
- Inference execution

### Core Layer

- Configuration
- Logging

Dependencies should flow toward the application logic,
not from business logic into UI implementation details.

---

## 5. SOLID Principles

### Single Responsibility Principle
Each component should have one clear responsibility.

### Open/Closed Principle
The detector should support future model implementations
without requiring changes to the UI.

### Liskov Substitution Principle
Alternative detector implementations must respect
the same detector contract.

### Interface Segregation Principle
Use small and focused interfaces.

### Dependency Inversion Principle
Application services should depend on abstractions
rather than directly constructing model implementations.

Avoid unnecessary abstractions and overengineering.

---

## 6. Features — v0.1.0

### Object Detection
- Pretrained YOLO26n model.
- Multiple object detection.
- Bounding boxes.
- Class labels.
- Confidence scores.

### Input
- Uploaded video files.
- Webcam input, subject to WSL camera availability.

### Detection Controls
- Confidence threshold.
- Processing device selection.
- Image size selection.

### Statistics
- FPS.
- Inference time.
- Current object count.
- Object class distribution.

### System
- CPU inference fallback.
- CUDA acceleration.
- Model loading status.
- Error handling.
- Resource cleanup.

---

## 7. Excluded Features

The following are outside v0.1.0:

- Custom model training.
- Dataset annotation.
- Object tracking.
- Persistent object IDs.
- Object counting across frames.
- Multiple camera streams.
- RTSP/IP camera support.
- Database.
- Authentication.
- REST API.
- Cloud inference.
- Docker deployment.
- Distributed processing.

---

## 8. Project Structure

```text
app/
├── core/
├── models/
├── schemas/
├── services/
├── ui/
└── main.py

tests/
models/
sample_videos/
docs/
.streamlit/

pyproject.toml
uv.lock
README.md
Summary.md
```

---

## 9. Development Milestones

### M1 — Project Foundation
- Initialize repository.
- Configure Python 3.14.
- Configure uv.
- Configure dependencies.
- Verify CUDA.
- Configure Ruff, mypy and pytest.
- Establish project structure.

**Deliverable:** Working development environment.

### M2 — YOLO Detection Engine
- Load YOLO26n.
- Implement detector abstraction.
- Implement detection service.
- Process static images.
- Extract detection results.
- Support CPU and CUDA.

**Deliverable:** Independent detection engine.

### M3 — Video Processing Pipeline
- Implement video service.
- Capture frames.
- Run inference.
- Annotate frames.
- Calculate performance statistics.
- Release resources correctly.

**Deliverable:** Working video detection pipeline.

### M4 — Streamlit Dashboard
- Build application layout.
- Add video upload.
- Add webcam input where supported.
- Add detection controls.
- Display processed frames.
- Display statistics.
- Add loading and error states.

**Deliverable:** Interactive application.

### M5 — Testing and Release
- Unit tests.
- Error handling tests.
- Ruff checks.
- mypy checks.
- pytest.
- Documentation.
- Git release.

**Deliverable:** v0.1.0 release.

---

## 10. Quality Standards

- Clean code and type hints.
- Single responsibility per component.
- Dependency injection where useful.
- Structured logging.
- Centralized configuration.
- Automated tests.
- Reproducible dependency lockfile.
- No unnecessary dependencies.
- No unnecessary GPU memory retention.
- Proper video resource cleanup.

---

## 11. Acceptance Criteria

- [ ] Environment setup works.
- [ ] CUDA is detected when available.
- [ ] YOLO26n loads.
- [ ] Static image detection works.
- [ ] Video detection works.
- [ ] Webcam works when accessible.
- [ ] Bounding boxes and labels display correctly.
- [ ] Confidence threshold works.
- [ ] FPS and inference time display.
- [ ] CPU fallback works.
- [ ] Resources are released correctly.
- [ ] Automated tests pass.
- [ ] Documentation is complete.
- [ ] Git release v0.1.0 is created.

---

## 12. Future Roadmap

| Version | Planned Direction |
|---|---|
| v0.2.0 | Object tracking |
| v0.3.0 | Object counting and zone detection |
| v0.4.0 | Custom model training |
| v0.5.0 | Detection history and analytics |
| v1.0.0 | Production-oriented application |

Future features are not commitments for v0.1.0.