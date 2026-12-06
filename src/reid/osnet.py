"""OSNet x0.25 inference adapter. Input: BGR uint8 crops; output: unit embeddings.

No implicit downloads or training. The smoke check uses an ImageNet checkpoint,
not a model fine-tuned on RoundaboutHD. See docs/osnet_smoke.md.
"""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.reid.base import ReIDModel
from third_party.deep_person_reid.osnet import osnet_x0_25

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_bgr(crop: np.ndarray) -> np.ndarray:
    if (not isinstance(crop, np.ndarray) or crop.dtype != np.uint8
            or crop.ndim != 3 or crop.shape[2] != 3 or not crop.size):
        raise ValueError("Expected a non-empty H x W x 3 uint8 BGR crop.")
    rgb = Image.fromarray(crop[:, :, ::-1]).resize((256, 128), Image.Resampling.BILINEAR)
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1).copy()


class OSNet(ReIDModel):
    def __init__(self, weights: str | Path, batch: int = 2, device: str = "cpu", allow_smoke: bool = False):
        if not 1 <= batch <= 128:
            raise ValueError("Batch size must be in 1..128.")
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("Device must be cpu, cuda or mps.")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available on this machine.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available in this environment.")
        self.batch = batch
        self.device = device
        # All feature layers must load; only the training classifier is unused.
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.metadata = {}
        if "model_state" in checkpoint:
            self.metadata = {k: v for k, v in checkpoint.items() if k != "model_state"}
            if checkpoint.get("model_name") != "osnet_x0_25" or checkpoint.get("input_wh") != [256, 128]:
                raise ValueError("Checkpoint architecture or input dimensions do not match this adapter.")
            if checkpoint.get("purpose") == "smoke" and not allow_smoke:
                raise ValueError("Smoke checkpoint is not a trained model; allow_smoke is for code checks only.")
            state = checkpoint["model_state"]
            classes = len(checkpoint["class_ids"])
        else:
            state, classes = checkpoint, 1000
        self.net = osnet_x0_25(num_classes=classes, pretrained=False)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.net.load_state_dict(state, strict=True)
        self.net.classifier = nn.Identity()
        self.net.eval().requires_grad_(False).to(device)
        self.mean, self.std = MEAN, STD

    def _prep(self, crop: np.ndarray) -> np.ndarray:
        return preprocess_bgr(crop)

    @torch.inference_mode()
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty((0, 512), dtype=np.float32)
        out = []
        for start in range(0, len(crops), self.batch):
            x = torch.from_numpy(np.stack([self._prep(c) for c in crops[start:start + self.batch]]))
            features = self.net(x.to(self.device)).float()
            norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
            if not torch.isfinite(features).all() or (norms <= 1e-12).any():
                raise ValueError("OSNet returned invalid or zero embeddings.")
            out.append((features / norms).cpu().numpy())
        return np.concatenate(out).astype(np.float32, copy=False)
