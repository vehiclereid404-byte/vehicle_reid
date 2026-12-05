"""TransReID (He et al., ICCV 2021): a Vision Transformer for ReID.
- SIE: the camera is added to the input, so the model can learn each camera's angle and light.
- JPM: the patches are shifted, shuffled and split into 4 groups; each group gives a "part" fingerprint.
Settings from the authors' VeRi-776 file (configs/VeRi/vit_transreid_stride.yml), without the viewpoint part of SIE:
our photos have no viewpoint labels. The Vision Transformer and its ImageNet weights come from timm.
Training follows the authors' code: batches of 16 cars x 4 photos, two lessons (name the car, and the triplet loss),
SGD with a warm-up and a cosine learning-rate curve, mixed precision.
Trimmed from https://github.com/damo-cv/TransReID, MIT License, Copyright (c) 2021 heshuting555."""
import copy
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from evaluate import evaluate, load_photos
from PIL import Image
from settings import REID
from timm.data.random_erasing import RandomErasing
from timm.scheduler import CosineLRScheduler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

SIZE = (256, 256)                  # height, width of the photos fed to the model
PATCH, STRIDE = 16, 12             # squares of 16 x 16 pixels, 12 apart (they overlap)
CAMERAS = 4
SIE_WEIGHT = 3.0                   # how strongly the camera is added
SHIFT, GROUPS = 8, 4               # JPM: shift the patches, then split them into 4 groups
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREPARE = T.Compose([T.Resize(SIZE), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

# training (the authors' VeRi-776 settings)
EPOCHS = 120
CARS, PHOTOS = 16, 4               # each batch: 16 cars, 4 photos of each
LR, BIAS_LR = 0.01, 0.02           # learning rate (biases learn twice as fast)
WEIGHT_DECAY, MOMENTUM = 1e-4, 0.9
WARMUP = 5                         # the first 5 epochs start gently: from 1% of LR up to LR
SEED = 1234
WORKERS = 8                        # processes that read and prepare photos
EVAL_EVERY = 10                    # grade val every 10 epochs, to watch it improve (the last model is kept)
TRAIN_PREPARE = T.Compose([
    T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(0.5),                                        # mirror half of the photos
    T.Pad(10), T.RandomCrop(SIZE),                                      # shift by up to 10 pixels
    T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3),
    RandomErasing(probability=0.5, mode="pixel", max_count=1, device="cpu")])    # hide a rectangle under noise


class TransReID(nn.Module):
    def __init__(self):
        super().__init__()
        vit = timm.create_model("vit_base_patch16_224.orig_in21k_ft_in1k", pretrained=True, drop_path_rate=0.1)
        self.patches = nn.Conv2d(3, vit.embed_dim, PATCH, STRIDE)         # the ImageNet filters, moved 12 at a time
        self.patches.load_state_dict(vit.patch_embed.proj.state_dict())
        self.summary = vit.cls_token                                       # the extra token that sums up the photo
        self.position = nn.Parameter(resize_positions(vit.pos_embed))
        self.camera = nn.Parameter(nn.init.trunc_normal_(torch.zeros(CAMERAS, 1, vit.embed_dim), std=0.02))
        self.blocks = vit.blocks[:-1]
        self.last = nn.Sequential(vit.blocks[-1], vit.norm)                # last block for the whole car
        self.jigsaw = copy.deepcopy(self.last)                             # its copy for the parts (JPM)

    def forward(self, images, cams):
        """The whole-car feature, and the 4 part features."""
        x = self.patches(images).flatten(2).transpose(1, 2)               # one row per square
        x = torch.cat([self.summary.expand(len(x), -1, -1), x], dim=1)
        x = self.blocks(x + self.position + SIE_WEIGHT * self.camera[cams])
        whole = self.last(x)[:, 0]
        parts = shuffle(x[:, 1:])
        size = parts.shape[1] // GROUPS
        parts = [self.jigsaw(torch.cat([x[:, :1], parts[:, i * size:(i + 1) * size]], dim=1))[:, 0]
                 for i in range(GROUPS)]
        return whole, parts


def resize_positions(position):
    """ImageNet's position table is for a 14 x 14 grid of squares; stretch it to our grid (21 x 21)."""
    grid = [(s - PATCH) // STRIDE + 1 for s in SIZE]
    old = int((position.shape[1] - 1) ** 0.5)
    table = position[:, 1:].reshape(1, old, old, -1).permute(0, 3, 1, 2)
    table = F.interpolate(table, size=grid, mode="bilinear").permute(0, 2, 3, 1).flatten(1, 2)
    return torch.cat([position[:, :1], table], dim=1).detach()


def shuffle(x):
    """JPM, as in the original code: move the first SHIFT - 1 squares to the end, then interleave the first and
    second half, so each group gets squares from all over the car."""
    x = torch.cat([x[:, SHIFT - 1:], x[:, :SHIFT - 1]], dim=1)
    if x.shape[1] % 2:
        x = torch.cat([x, x[:, -2:-1]], dim=1)
    b, n, d = x.shape
    return x.view(b, 2, n // 2, d).transpose(1, 2).reshape(b, n, d)


def load(run_dir):
    """The model trained in run_dir; if there is none, TransReID as it starts: ImageNet weights, nothing learned
    for ReID yet."""
    model = TransReID()
    if (run_dir / "model.pth").exists():
        model.load_state_dict(torch.load(run_dir / "model.pth", map_location="cpu"))
    return model.to(DEVICE).eval()


@torch.no_grad()
def fingerprints(model, images, cams):
    """The whole-car feature followed by the 4 part features (each divided by 4), as in the original code."""
    whole, parts = model(torch.stack([PREPARE(i) for i in images]).to(DEVICE), torch.as_tensor(cams, device=DEVICE))
    return torch.cat([whole] + [p / GROUPS for p in parts], dim=1).cpu().numpy()


class TrainingPhotos(Dataset):
    """The training photos, changed a little each time: (picture, car number 0-224, camera 0-3)."""
    def __init__(self):
        photos = pd.read_csv(REID / "crops.csv").query("split == 'train'")
        self.files = photos.file.tolist()
        self.cars = pd.factorize(photos.vehicle_id)[0]
        self.cams = (photos.cam.str[3:].astype(int) - 1).tolist()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return TRAIN_PREPARE(Image.open(REID / self.files[i]).convert("RGB")), self.cars[i], self.cams[i]


def batches(cars):
    """One epoch of batches, as the authors' RandomIdentitySampler: each car's photos are shuffled and cut into
    groups of 4; then again and again 16 random cars each give their next group, until fewer than 16 cars have
    groups left."""
    groups = {}
    for car, photos in pd.Series(range(len(cars))).groupby(cars):
        photos = list(photos)
        photos = random.sample(photos, len(photos)) if len(photos) >= PHOTOS else random.choices(photos, k=PHOTOS)
        groups[car] = [photos[i:i + PHOTOS] for i in range(0, len(photos) - PHOTOS + 1, PHOTOS)]
    while len(groups) >= CARS:
        batch = []
        for car in random.sample(list(groups), CARS):
            batch += groups[car].pop(0)
            if not groups[car]:
                del groups[car]
        yield batch


class Heads(nn.Module):
    """Only for training: for each of the 5 features (whole car + 4 parts), a BatchNorm (its shift kept at 0)
    and a layer that names the car."""
    def __init__(self, cars, dim=768):
        super().__init__()
        self.norms = nn.ModuleList(nn.BatchNorm1d(dim) for _ in range(1 + GROUPS))
        self.namers = nn.ModuleList(nn.Linear(dim, cars, bias=False) for _ in range(1 + GROUPS))
        for norm, namer in zip(self.norms, self.namers):
            norm.bias.requires_grad_(False)
            nn.init.normal_(namer.weight, std=0.001)

    def forward(self, features):
        return [namer(norm(f)) for f, norm, namer in zip(features, self.norms, self.namers)]


def triplet(features, cars):
    """For each photo, the farthest photo of the same car must be closer than the closest photo of another car
    (soft-margin triplet loss with the hardest pair in the batch)."""
    square = features.pow(2).sum(1)
    distance = (square[:, None] + square[None, :] - 2 * features @ features.T).clamp(min=1e-12).sqrt()
    same = cars[:, None] == cars[None, :]
    farthest_same = distance.masked_fill(~same, 0).max(1).values
    closest_other = distance.masked_fill(same, float("inf")).min(1).values
    return F.soft_margin_loss(closest_other - farthest_same, torch.ones_like(farthest_same))


def lessons(scores, features, cars):
    """The two losses, combined as the authors do: half for the whole car, half for the average of the 4 parts."""
    def half_half(losses):
        return 0.5 * losses[0] + 0.5 * sum(losses[1:]) / len(losses[1:])
    return (half_half([F.cross_entropy(s, cars) for s in scores]),
            half_half([triplet(f, cars) for f in features]))


def grade_val(model):
    """mAP and Rank-1 on the val photos."""
    photos = load_photos("val")
    rows = []
    for start in range(0, len(photos), 128):
        part = photos[start:start + 128]
        rows.append(fingerprints(model, [Image.open(REID / f).convert("RGB") for f in part.file],
                                 (part.cam.str[3:].astype(int) - 1).tolist()))
    return evaluate(np.concatenate(rows), photos)


def train(run_dir):
    """Trains TransReID on the training photos. After every epoch: a row in metrics.csv and last.pth (to continue
    if it stops); every EVAL_EVERY epochs also the val grades. At the end: model.pth."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    data = TrainingPhotos()
    model = TransReID().to(DEVICE)
    heads = Heads(data.cars.max() + 1).to(DEVICE)
    named = [(n, p) for n, p in [*model.named_parameters(), *heads.named_parameters()] if p.requires_grad]
    optimizer = torch.optim.SGD([{"params": [p for n, p in named if "bias" not in n], "lr": LR},
                                 {"params": [p for n, p in named if "bias" in n], "lr": BIAS_LR}],
                                momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    schedule = CosineLRScheduler(optimizer, t_initial=EPOCHS, lr_min=0.002 * LR, warmup_t=WARMUP,
                                 warmup_lr_init=0.01 * LR)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")      # mixed precision: faster on the GPU

    first, last = 1, run_dir / "last.pth"
    if last.exists():                                                   # continue a stopped training
        saved = torch.load(last, map_location=DEVICE)
        for part, name in [(model, "model"), (heads, "heads"), (optimizer, "optimizer"), (scaler, "scaler")]:
            part.load_state_dict(saved[name])
        first = saved["epoch"] + 1
    print(f"training on {DEVICE}: {len(data)} photos of {heads.namers[0].out_features} cars, from epoch {first}")

    for epoch in range(first, EPOCHS + 1):
        schedule.step(epoch)
        model.train()
        heads.train()
        start, sums, n = time.time(), np.zeros(3), 0
        for images, cars, cams in DataLoader(data, batch_sampler=batches(data.cars), num_workers=WORKERS):
            images, cars, cams = images.to(DEVICE), cars.to(DEVICE), cams.to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                whole, parts = model(images, cams)
                scores = heads([whole] + parts)
                name_loss, triplet_loss = lessons(scores, [whole] + parts, cars)
            optimizer.zero_grad()
            scaler.scale(name_loss + triplet_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sums += [name_loss.item(), triplet_loss.item(), (scores[0].argmax(1) == cars).float().mean().item()]
            n += 1
            if n % 100 == 0:
                print(f"epoch {epoch}, batch {n}: name loss {sums[0] / n:.3f}, triplet loss {sums[1] / n:.3f}",
                      flush=True)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "name loss": sums[0] / n,
               "triplet loss": sums[1] / n, "train accuracy": sums[2] / n, "minutes": (time.time() - start) / 60,
               "val mAP": None, "val Rank-1": None}
        if epoch % EVAL_EVERY == 0 or epoch == EPOCHS:
            score = grade_val(model.eval())
            row["val mAP"], row["val Rank-1"] = score["mAP"], score["Rank-1"]
        pd.DataFrame([row]).to_csv(run_dir / "metrics.csv", mode="a", header=epoch == 1, index=False)
        print(", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        torch.save({"model": model.state_dict(), "heads": heads.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch}, last)
    torch.save(model.state_dict(), run_dir / "model.pth")
    print("done:", run_dir / "model.pth")
