"""TransReID step 3 from notebooks/4.1-sh-kaggle-reid.ipynb: ViT-B/16 + BNNeck, trained with ID + triplet loss.

So far only the ViT baseline of TransReID (no SIE camera embedding, no JPM branch; parts 5 and 6 of the notebook).
"""
import cv2
import numpy as np
import timm
import torch
from torch import nn

from src.reid.base import ReIDModel

MEAN = STD = 0.5  # the normalisation this ViT was pretrained and fine-tuned with


class ReIDNet(nn.Module):
    """Same layers as notebook cell 2.3, so the saved state_dict loads into it."""

    def __init__(self, num_classes: int, name: str = "vit_base_patch16_224", img: int = 224):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=False, num_classes=0, img_size=img)
        d = self.backbone.num_features  # 768
        self.bnneck = nn.BatchNorm1d(d)
        self.classifier = nn.Linear(d, num_classes, bias=False)  # only used in training

    def forward(self, x):
        return self.bnneck(self.backbone(x))  # eval: the BNNeck feature is the embedding


class TransReIDStep3(ReIDModel):
    def __init__(self, weights: str, img: int = 224, batch: int = 64, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        state = torch.load(weights, map_location="cpu")
        self.net = ReIDNet(state["classifier.weight"].shape[0], img=img)
        self.net.load_state_dict(state)
        self.net.eval().to(self.device)
        self.img, self.batch = img, batch

    def _prep(self, crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img, self.img), interpolation=cv2.INTER_CUBIC)
        return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)  # HWC -> CHW

    @torch.no_grad()
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(crops), self.batch):
            x = torch.from_numpy(np.stack([self._prep(c) for c in crops[i:i + self.batch]])).to(self.device)
            out.append(self.net(x).float().cpu())
        return nn.functional.normalize(torch.cat(out), dim=1).numpy()
