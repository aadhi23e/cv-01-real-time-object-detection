from pathlib import Path

from ultralytics import YOLO

model_path = Path("models/yolo26n.pt")

if not model_path.exists():
    model = YOLO("yolo26n.pt")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(Path("yolo26n.pt").read_bytes())

print("Model saved:", model_path.resolve())
print("Model size:", round(model_path.stat().st_size / 1024**2, 2), "MB")
"""
Expected:

models/
└── yolo26n.pt
"""
