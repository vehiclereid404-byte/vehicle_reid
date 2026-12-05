"""YOLOv9 (GPL-3.0), via Ultralytics. Installed with: pip install ultralytics"""
import torch
from ultralytics import YOLO

WEIGHTS = "yolov9c.pt"   # Ultralytics' YOLOv9 Compact; downloads itself
RESOLUTION = 1280         # size the model sees, a multiple of 32
EPOCHS = 50               # maximum; training stops earlier when val stops improving (patience below)
BATCH_SIZE = 8
PATIENCE = 10
CONF_THRESHOLD = 0.001    # keep unsure boxes too: mAP needs them


def train(data_dir, run_dir):
    device = 0 if torch.cuda.is_available() else "cpu"
    last = run_dir / "weights" / "last.pt"            # saved after every finished epoch
    resume = last.exists()                             # continue a stopped training instead of starting over
    print("training on:", device, "| starting from:", last if resume else WEIGHTS)
    model = YOLO(str(last) if resume else WEIGHTS)
    model.train(data=str(data_dir / "data.yaml"), imgsz=RESOLUTION, epochs=EPOCHS, batch=BATCH_SIZE,
                device=device, patience=PATIENCE, resume=resume,
                project=str(run_dir.parent), name=run_dir.name, exist_ok=True)


def load(run_dir):
    return YOLO(str(run_dir / "weights" / "best.pt"))


def predict(model, image):
    found = model.predict(image, imgsz=RESOLUTION, conf=CONF_THRESHOLD, verbose=False)[0]
    return [(x1, y1, x2, y2, score)
            for (x1, y1, x2, y2), score in zip(found.boxes.xyxy.tolist(), found.boxes.conf.tolist())]
