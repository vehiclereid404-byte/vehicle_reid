"""DETR (Facebook, Apache-2.0) through Hugging Face transformers, with any timm CNN as the backbone.
Chosen because it runs on the Hailo-8L: plain attention only, no GridSample.
It starts from ImageNet weights in the backbone and from Facebook's COCO-trained DETR everywhere else they fit."""
import json
import random

import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchmetrics.detection import MeanAveragePrecision
from torchvision.transforms.functional import normalize, to_tensor
from transformers import DetrConfig, DetrForObjectDetection

DEFAULT = {
    "backbone": "resnet18",   # any timm CNN, for example "resnet34", "resnet50", "efficientnet_b0"
    "size": [800, 800],       # [height, width] the model sees; Hailo's DETR-R18 uses 800 x 800
    "queries": 100,           # most boxes it can give per picture (we have at most 28 cars)
    "epochs": 150,            # maximum; training stops earlier when val stops improving
    "patience": 20,           # stop after this many epochs without a better val mAP
    "batch_size": 8,          # make it 4 if you get "CUDA out of memory"
    "lr": 1e-4,               # learning rate of the transformer and the box head
    "lr_backbone": 1e-5,      # 10x slower in the backbone, to keep what it learned on ImageNet
    "weight_decay": 1e-4,
    "seed": 0,                # same seed, same result: runs can be compared fairly
    "start": None,            # None: ImageNet + COCO weights; or a finished run to fine-tune, e.g. "detr_r18_800"
    "mix": None,              # None: only work/data/train; or {folder of work/data: share of each epoch}
}
RUNS = {                      # one line per run: its folder name in runs/ and what differs from DEFAULT
    "detr_r18_800": {},
    "detr_r18_1088x1920": {"size": [1088, 1920]},
    "detr_r18_800_crops": {"start": "detr_r18_800",       # the 800 run, fine-tuned on full frames + crops
                           "mix": {"train": 0.5, "train_fixed": 0.25, "train_random": 0.25}},
    # "detr_r50_800": {"backbone": "resnet50"},     # another backbone is one more line like this
}
START_FROM = "facebook/detr-resnet-50"    # COCO-trained DETR; we copy every part whose shape fits
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet colour averages, as the backbone expects
THRESHOLD = 0.01              # keep unsure boxes too: mAP needs them
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"  # NVIDIA, Mac GPU or CPU


def to_input(image, size):
    """A PIL picture as the model wants it: resized to size, colours normalised."""
    return normalize(to_tensor(image.resize((size[1], size[0]), Image.BILINEAR)), MEAN, STD)


class Pictures(Dataset):
    """Pictures and their boxes. The labels are YOLO files (class cx cy w h, as fractions of the picture),
    so resizing the picture does not change them."""

    def __init__(self, folder, size, flip):
        self.paths = sorted((folder / "images").glob("*.jpg"))
        self.size, self.flip = size, flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        lines = (path.parent.parent / "labels" / f"{path.stem}.txt").read_text().splitlines()
        boxes = torch.tensor([[float(v) for v in line.split()[1:]] for line in lines if line.strip()]).reshape(-1, 4)
        image = to_input(Image.open(path).convert("RGB"), self.size)
        if self.flip and random.random() < 0.5:          # mirror half of the training pictures
            image = image.flip(-1)
            boxes[:, 0] = 1 - boxes[:, 0]
        return image, {"class_labels": torch.zeros(len(boxes), dtype=torch.long), "boxes": boxes}


def stack(batch):
    """Pictures of one size go into one tensor; boxes stay a list (each picture has a different number)."""
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def training_pictures(data_dir, o):
    """The training pictures of one epoch. With o["mix"], each folder gets its share of every epoch, drawn at
    random (a crop may come twice in an epoch and another not at all). An epoch is as long as it takes to draw
    the first folder's number of pictures from it."""
    if not o["mix"]:
        return DataLoader(Pictures(data_dir / "train", o["size"], flip=True), batch_size=o["batch_size"],
                          shuffle=True, drop_last=True, num_workers=4, collate_fn=stack)
    parts = [Pictures(data_dir / folder, o["size"], flip=True) for folder in o["mix"]]
    chance = [share / len(part) for part, share in zip(parts, o["mix"].values()) for _ in range(len(part))]
    per_epoch = round(len(parts[0]) / next(iter(o["mix"].values())))
    return DataLoader(ConcatDataset(parts), batch_size=o["batch_size"], drop_last=True, num_workers=4,
                      collate_fn=stack, sampler=WeightedRandomSampler(chance, per_epoch))


def build(o):
    """A new DETR: ImageNet weights in the backbone, COCO weights everywhere else they fit."""
    config = DetrConfig(use_timm_backbone=True, backbone=o["backbone"], num_labels=1,
                        num_queries=o["queries"], auxiliary_loss=True)
    model = DetrForObjectDetection(config)
    imagenet = timm.create_model(o["backbone"], pretrained=True).state_dict()
    missing, _ = model.model.backbone.model.load_state_dict(imagenet, strict=False)   # its classifier isn't used
    assert not missing, f"backbone weights missing: {missing}"
    coco = DetrForObjectDetection.from_pretrained(START_FROM, revision="no_timm").state_dict()
    mine = model.state_dict()
    fits = {k: v for k, v in coco.items() if "backbone" not in k and k in mine and mine[k].shape == v.shape}
    model.load_state_dict(fits, strict=False)
    print("from COCO:", len(fits), "tensors | new:", [k for k in mine if "backbone" not in k and k not in fits])
    return model


def scores_and_boxes(found):
    """Per query: the chance it is a vehicle (the last column means "nothing here") and its box."""
    return found.logits.softmax(-1)[..., 0], found.pred_boxes


@torch.no_grad()
def val_map(model, folder, size, device):
    """mAP on the val pictures (boxes as fractions: the overlap of two boxes doesn't change with that)."""
    model.eval()
    metric = MeanAveragePrecision(box_format="cxcywh")
    for images, targets in DataLoader(Pictures(folder, size, flip=False), batch_size=8, num_workers=4,
                                      collate_fn=stack):
        scores, boxes = scores_and_boxes(model(pixel_values=images.to(device)))
        metric.update([{"boxes": b, "scores": s, "labels": torch.zeros(len(s), dtype=torch.long)}
                       for b, s in zip(boxes.cpu(), scores.cpu())],
                      [{"boxes": t["boxes"], "labels": t["class_labels"]} for t in targets])
    result = metric.compute()
    return {"map": result["map"].item(), "map_50": result["map_50"].item()}


def train(data_dir, run_dir):
    o = {**DEFAULT, **RUNS[run_dir.name]}
    device = DEVICE
    random.seed(o["seed"])
    torch.manual_seed(o["seed"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "options.json").write_text(json.dumps(o, indent=2))
    if o["start"]:                                       # fine-tune a finished run: same model, its weights
        model = DetrForObjectDetection.from_pretrained(str(run_dir.parent / o["start"] / "best")).to(device)
    else:
        model = build(o).to(device)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": o["lr_backbone"]}, {"params": rest, "lr": o["lr"]}],
                                  weight_decay=o["weight_decay"])
    pictures = training_pictures(data_dir, o)
    state = {"epoch": 0, "best": -1.0, "waited": 0, "log": []}
    last = run_dir / "last.pt"                           # saved after every epoch
    if last.exists():                                    # continue a stopped training instead of starting over
        saved = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
    print("training on:", device, "| starting after epoch", state["epoch"])
    while state["epoch"] < o["epochs"] and state["waited"] < o["patience"]:
        model.train()
        losses = []
        for images, targets in pictures:
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = model(pixel_values=images.to(device), labels=targets).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)   # no sudden big changes
            optimizer.step()
            losses.append(loss.item())
        val = val_map(model, data_dir / "valid", o["size"], device)
        state["epoch"] += 1
        state["log"].append({"epoch": state["epoch"], "train_loss": sum(losses) / len(losses), **val})
        if val["map"] > state["best"] + 0.001:          # better on val: keep this model
            state["best"], state["waited"] = val["map"], 0
            model.save_pretrained(run_dir / "best")
        else:
            state["waited"] += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, last)
        pd.DataFrame(state["log"]).to_csv(run_dir / "metrics.csv", index=False)
        print(state["log"][-1])


def load(run_dir):
    device = DEVICE
    model = DetrForObjectDetection.from_pretrained(str(run_dir / "best")).to(device).eval()
    model.size = json.loads((run_dir / "options.json").read_text())["size"]   # predict() resizes to this
    return model


@torch.no_grad()
def predict(model, image):
    device = next(model.parameters()).device
    scores, boxes = scores_and_boxes(model(pixel_values=to_input(image, model.size)[None].to(device)))
    width, height = image.size
    return [((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height, s)
            for (cx, cy, w, h), s in zip(boxes[0].tolist(), scores[0].tolist()) if s >= THRESHOLD]
