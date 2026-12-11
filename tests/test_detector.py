from pathlib import Path

import pytest
import torch

from app.models.detector import YOLODetector


def test_auto_device_selects_cuda_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert YOLODetector.resolve_device("auto") == "0"


def test_auto_device_selects_cpu_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert YOLODetector.resolve_device("auto") == "cpu"


def test_cuda_device_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert YOLODetector.resolve_device("cuda") == "0"


def test_cpu_device_selection() -> None:
    assert YOLODetector.resolve_device("cpu") == "cpu"


def test_cuda_selection_fails_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA was requested"):
        YOLODetector.resolve_device("cuda")


def test_invalid_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        YOLODetector.resolve_device("tpu")


def test_missing_model_file_is_rejected() -> None:
    with pytest.raises(FileNotFoundError, match="weights not found"):
        YOLODetector(Path("models/nonexistent.pt"))
