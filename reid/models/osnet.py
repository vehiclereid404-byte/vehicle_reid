"""OSNet (Zhou et al., ICCV 2019): a small CNN for ReID, light enough for the Raspberry Pi 5 + Hailo-8L.
"Omni-scale": each block looks at the car at several sizes at once (small details like lights, and the whole shape).

The network code is the unmodified torchreid file in third_party/deep_person_reid/osnet.py (MIT licence).
This file is the same idea as Mila's adapter (src/reid/osnet.py, branch reid/osnet-cross-camera), written with the
three functions every file in reid/models/ has, so the rest of the project (predict, fingerprint_tracks, matching)
treats OSNet exactly like TransReID.

Today's model: OSNet x0.25 trained by Mila for 20 epochs on Colab (runs/osnet_x025_e20/model.pth, her best.pt;
val mAP 0.845, Rank-1 90.0%). Training here follows later (src/reid/COMPARISON.md), so train() is not written yet."""
import importlib.util

import numpy as np
import torch
from settings import ROOT
from torch import nn

SIZE = (256, 128)                  # width, height: a landscape box, closer to a car's shape than the person-ReID 128 x 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # ImageNet colours: OSNet's starting weights were trained with them
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 64

# The torchreid file sits outside reid/, so it is loaded by its path (as matching/evaluate.py loads tracking's code).
spec = importlib.util.spec_from_file_location("torchreid_osnet", ROOT / "third_party" / "deep_person_reid" / "osnet.py")
torchreid_osnet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(torchreid_osnet)


def prepare(image):
    """One PIL photo -> the numbers OSNet reads: 256 x 128 pixels (bilinear, as in Mila's training), scaled to 0-1,
    then ImageNet's average colour subtracted. Same steps as Mila's preprocess_bgr."""
    x = np.asarray(image.convert("RGB").resize(SIZE, resample=2), np.float32) / 255     # 2 = bilinear
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())                # height x width x colour -> colour first


def load(run_dir):
    """The model trained in run_dir (model.pth: Mila's checkpoint, a dict with the weights in "model_state")."""
    saved = torch.load(run_dir / "model.pth", map_location="cpu", weights_only=True)
    if saved["model_name"] != "osnet_x0_25" or saved["input_wh"] != list(SIZE):
        raise ValueError("this file loads OSNet x0.25 at 256 x 128 (width x height)")
    net = torchreid_osnet.osnet_x0_25(num_classes=len(saved["class_ids"]), pretrained=False)
    net.load_state_dict(saved["model_state"])                          # every layer must fit (strict)
    net.classifier = nn.Identity()                                     # the layer that names the 225 train cars: not needed
    return net.to(DEVICE).eval()


@torch.no_grad()
def fingerprints(model, images, cams):
    """512 numbers per photo, length 1. cams is not used: OSNet has no camera input (TransReID's SIE has one)."""
    rows = []
    for start in range(0, len(images), BATCH):
        x = torch.stack([prepare(i) for i in images[start:start + BATCH]]).to(DEVICE)
        f = model(x).float()                                           # in eval mode: the pooled 512-number feature
        rows.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(rows)


def train(run_dir):
    raise NotImplementedError("OSNet training follows the shared recipe in src/reid/COMPARISON.md (Mila)")
