"""TransReID (He et al., ICCV 2021): a Vision Transformer for ReID.
- SIE: the camera is added to the input, so the model can learn each camera's angle and light.
- JPM: the patches are shifted, shuffled and split into 4 groups; each group gives a "part" fingerprint.
Settings from the authors' VeRi-776 file (configs/VeRi/vit_transreid_stride.yml), without the viewpoint part of SIE:
our photos have no viewpoint labels. The Vision Transformer and its ImageNet weights come from timm.
Trimmed from https://github.com/damo-cv/TransReID, MIT License, Copyright (c) 2021 heshuting555."""
import copy

import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms as T

SIZE = (256, 256)                  # height, width of the photos fed to the model
PATCH, STRIDE = 16, 12             # squares of 16 x 16 pixels, 12 apart (they overlap)
CAMERAS = 4
SIE_WEIGHT = 3.0                   # how strongly the camera is added
SHIFT, GROUPS = 8, 4               # JPM: shift the patches, then split them into 4 groups
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREPARE = T.Compose([T.Resize(SIZE), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])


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
