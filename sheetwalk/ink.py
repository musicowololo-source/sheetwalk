"""Read ink on an unrolled winding with an open detector for scans of about 9 micrometres.

Two detectors are known by name, others of the same two networks can be given as a file or an address:

  argus-v3   (https://huggingface.co/ruiconte/argus-v3, MIT) goes on from Reader V3 by Domenico Russo;
             the network is the one of the Vesuvius Challenge team's ink_9um models, written again
             below. 7 seconds for a square centimetre on four processor cores
  reader-v5  (https://huggingface.co/domenicor046/reader-v5, CC BY-NC 4.0), also by Domenico Russo; of
             its parts the one that sees the layers as a volume, see volumetric.py. 16 seconds

Nothing of the training code is needed, and the files of weights are read as plain data: nothing in
them can run. Needs PyTorch: pip install "sheetwalk[ink]"
"""

import os
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import volumetric
from .volumes import read_file

HUB = "https://huggingface.co/"
KNOWN = {
    "argus-v3": HUB + "ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
    "reader-v5": HUB + "domenicor046/reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt",
}
PIXEL = 9.4  # um, what they were trained on
WIDTHS = (32, 64, 128, 256, 320, 320)
BLANK, FULL = 0.25, 0.75  # its answers for bare papyrus and for ink: the labels were smoothed
FILLED = 0.3  # share of a patch that must be papyrus


def _act(x):
    return F.leaky_relu(x, 0.01)


class Conv(nn.Module):
    def __init__(self, a, b, kernel=3, stride=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(b, affine=True)

    def forward(self, x):
        return self.norm(self.conv(x))


class Block(nn.Module):
    """Residual block, the first of a stage halves the image."""

    def __init__(self, a, b, stride):
        super().__init__()
        self.conv1, self.conv2, self.stride = Conv(a, b, 3, stride), Conv(b, b), stride
        self.skip = nn.ModuleList([nn.Identity(), Conv(a, b, 1, 1, False)]) if a != b else None

    def forward(self, x):
        way = F.avg_pool2d(x, self.stride) if self.stride > 1 else x
        return _act(self.conv2(_act(self.conv1(x))) + (self.skip[1](way) if self.skip else way))


class Network(nn.Module):
    """A small 3D stem that weighs the layers, then a residual U-Net on the flat image."""

    layers, patch, holes = 17, 256, False  # it reads blocks of 17 x 256 x 256 voxels, holes like papyrus

    def __init__(self, blocks, stem=16):
        super().__init__()
        self.features = nn.ModuleList(
            [nn.Conv3d(1, stem, 3, padding=1, bias=False), nn.InstanceNorm3d(stem, affine=True), nn.Identity()]
            + [nn.Conv3d(stem, stem, 3, padding=1, bias=False), nn.InstanceNorm3d(stem, affine=True)]
        )
        self.attention = nn.Conv3d(stem, 1, 1)
        self.stem = Conv(2 * stem, WIDTHS[0])
        self.down, before = nn.ModuleList(), WIDTHS[0]
        for stage, (width, count) in enumerate(zip(WIDTHS, blocks)):
            first = Block(before, width, 2 if stage else 1)
            self.down.append(nn.ModuleList([first] + [Block(width, width, 1) for _ in range(count - 1)]))
            before = width
        pairs = list(zip(WIDTHS[:0:-1], WIDTHS[-2::-1]))
        self.up = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2) for a, b in pairs])
        self.join = nn.ModuleList([Conv(2 * b, b) for _, b in pairs])
        self.head = nn.Conv2d(WIDTHS[0], 1, 1)

    def forward(self, x):
        for conv, norm in (self.features[:2], self.features[3:]):
            x = _act(norm(conv(x)))
        share = torch.softmax(self.attention(x).float(), 2)
        x, kept = _act(self.stem(torch.cat([(x * share).sum(2), x.amax(2)], 1))), []
        for stage in self.down:
            for block in stage:
                x = block(x)
            kept.append(x)
        for up, join, side in zip(self.up, self.join, kept[-2::-1]):
            x = _act(join(torch.cat([up(x), side], 1)))
        return self.head(x)[:, 0]


# names of the published weights -> names here
NAMES = (
    (r"^depth_fusion\.features\.", "features."),
    (r"^depth_fusion\.attention_logits\.", "attention."),
    (r"^network\.shared_encoder\.stem\.convs\.0\.", "stem."),
    (r"^network\.shared_encoder\.stages\.(\d+)\.blocks\.", r"down.\1."),
    (r"^network\.shared_decoder\.transpconvs\.", "up."),
    (r"^network\.shared_decoder\.stages\.(\d+)\.convs\.0\.", r"join.\1."),
    (r"^network\.task_heads\.ink\.", "head."),
)


def fetch(source):
    """The file of weights, downloaded once."""
    source = KNOWN.get(str(source), source)
    if not str(source).startswith("http"):
        return Path(source)
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sheetwalk"
    file = folder / "-".join(str(source).split("/")[3:])
    if not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        data = read_file(source)
        if data is None:
            raise FileNotFoundError(source)
        part.write_bytes(data)
        part.rename(file)
    return file


def load(source="argus-v3"):
    """The network with its published weights."""
    stored = torch.load(fetch(source), map_location="cpu", weights_only=True)
    if "state_dict" in stored:
        return volumetric.Reader(stored["state_dict"])
    found = {}
    for name, value in stored["model"].items():
        if "all_modules" in name or "seg_layers" in name:
            continue  # second names of the same weights, and heads used in training only
        for old, new in NAMES:
            name = re.sub(old, new, name)
        found[name] = value.float()
    blocks = [1 + max(int(k.split(".")[2]) for k in found if k.startswith(f"down.{i}.")) for i in range(len(WIDTHS))]
    network = Network(blocks)
    network.load_state_dict(found)
    return network.eval()


def contrast(block, holes=False):
    """A block of the scan by its own median and spread, without its darkest and brightest hundredth.

    holes: places without a scan, which are 0, stay 0 and have no say in the rest
    """
    empty = block <= 0 if holes else None
    known = block[~empty] if holes and not empty.all() else block
    low, high = np.percentile(known, (1, 99))
    known, block = (np.clip(a.astype(np.float32), np.float32(low), np.float32(high)) for a in (known, block))
    middle = np.median(known)
    spread = 1.4826 * np.median(np.abs(known - middle))
    block = (block - middle) / np.float32(spread if spread > 1e-6 else max(known.std(), 1e-6))
    if holes:
        block[empty] = 0
    return block


def read(network, layers, stride=None, batch=4):
    """Ink in a stack of layers, the outermost first: 0 for bare papyrus, 1 for ink.

    Patches overlap, by half if no stride is given; their middle counts most.
    """
    patch = network.patch
    stride = stride or patch // 2
    height, width = layers.shape[1:]
    layers = np.pad(layers, ((0, 0), (0, max(0, patch - height)), (0, max(0, patch - width))))
    ends = [n - patch for n in layers.shape[1:]]
    corners = [
        (y, x)
        for y in sorted({*range(0, ends[0], stride), ends[0]})
        for x in sorted({*range(0, ends[1], stride), ends[1]})
    ]
    cut = lambda y, x: layers[:, y : y + patch, x : x + patch]
    corners = [c for c in corners if (cut(*c)[len(layers) // 2] > 0).mean() > FILLED]
    window = np.maximum(np.outer(np.hanning(patch), np.hanning(patch)), 0.02).astype(np.float32)
    total, weight = np.zeros((2,) + layers.shape[1:], np.float32)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        for k in range(0, len(corners), batch):
            blocks = [contrast(cut(*c), network.holes)[: network.layers] for c in corners[k : k + batch]]
            blocks = np.stack(blocks)[:, None]
            answer = torch.sigmoid(network(torch.from_numpy(blocks)).float()).numpy()
            for (y, x), part in zip(corners[k : k + batch], answer):
                total[y : y + patch, x : x + patch] += part * window
                weight[y : y + patch, x : x + patch] += window
    ink = np.where(weight > 0, total / np.maximum(weight, 1e-6), BLANK)
    return np.clip((ink - BLANK) / (FULL - BLANK), 0, 1)[:height, :width]
