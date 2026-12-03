"""RF-DETR Medium (Apache-2.0). Installed with: pip install "rfdetr[train,loggers]"."""
import torch
from rfdetr import RFDETRMedium

RESOLUTION = 1280      # size the model sees (from analysis/detection/box_sizes.py); a multiple of 32
EPOCHS = 50            # maximum; training stops earlier when val stops improving
BATCH_SIZE = 4         # make it 2 if you get "CUDA out of memory"
GRAD_ACCUM = 4         # BATCH_SIZE x GRAD_ACCUM = 16 pictures per update
LR = 1e-4
THRESHOLD = 0.01       # keep unsure boxes too: mAP needs them


def train(data_dir, run_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    last = run_dir / "last.ckpt"                         # saved after every finished epoch
    resume = str(last) if last.exists() else None        # continue a stopped training instead of starting over
    print("training on:", device, "| starting from:", last if resume else "the beginning")
    model = RFDETRMedium(resolution=RESOLUTION)          # starts from ready-made weights (downloads itself)
    model.train(dataset_dir=str(data_dir), output_dir=str(run_dir), device=device, resume=resume,
                epochs=EPOCHS, batch_size=BATCH_SIZE, grad_accum_steps=GRAD_ACCUM, lr=LR,
                early_stopping=True, early_stopping_patience=10,
                mlflow=True, project="detection", run=run_dir.name)


def load(run_dir):
    return RFDETRMedium(pretrain_weights=str(run_dir / "checkpoint_best_total.pth"),
                        resolution=RESOLUTION, num_classes=1)


def predict(model, image):
    found = model.predict(image, threshold=THRESHOLD)
    return [(x1, y1, x2, y2, score)
            for (x1, y1, x2, y2), score in zip(found.xyxy.tolist(), found.confidence.tolist())]
