"""Read ink on an unrolled winding with an open detector for scans of about 9 micrometres.

Five detectors are known by name, others of the same three networks can be given as a file or an address:

  argus-v3   (https://huggingface.co/ruiconte/argus-v3, MIT) goes on from Reader V3 by Domenico Russo;
             the network is the one of the Vesuvius Challenge team's ink_9um models, written again
             below. 10 seconds for a square centimetre on four processor cores
  reader-v4  (https://huggingface.co/domenicor046/reader-v4, MIT) by Domenico Russo, the same network
             trained from scratch on thinner labels: it draws strokes as wide as the pen. As fast
  rectina-m6 (https://huggingface.co/evilaliv3/rectina, MIT) by evilaliv3, the same network again,
             trained on 87 segments of eight scrolls. As fast
  reader-v5  (https://huggingface.co/domenicor046/reader-v5, CC BY-NC 4.0), also by Domenico Russo; of
             its parts the one that sees the layers as a volume, see volumetric.py. 40 seconds
  studio     (https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt, CC BY-NC 4.0) by Priyank
             Aranke, which sees less than half a letter at a time, see studio.py. 4 minutes

Nothing of the training code is needed, and the files of weights are read as plain data: nothing in
them can run. Needs PyTorch: pip install "sheetwalk[ink]"
"""

import os
import re
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import studio, volumetric
from .volumes import read_file

HUB = "https://huggingface.co/"
KNOWN = {
    "argus-v3": HUB + "ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
    "reader-v4": HUB + "domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth",
    "reader-v5": HUB + "domenicor046/reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt",
    "rectina-m6": HUB + "evilaliv3/rectina/resolve/237afe255f8bc31ba10c8e8b2f751cba47ba4b70/m6/ckpt_020000.pth",
    "studio": "https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/"
    "studio-softloss-20261023/studio-softloss-20261023-ema.safetensors",
}
PIXEL = 9.4  # um, what they were trained on
WIDTHS = (32, 64, 128, 256, 320, 320)
BLANK, FULL = 0.25, 0.75  # its answers for bare papyrus and for ink: the labels were smoothed
FILLED = 0.3  # share of a patch that must be papyrus
ORDER = torch.channels_last  # of the numbers of a flat image in memory: faster
STREAMS = 4  # most blocks that are read at the same time, for the sake of memory


def _act(x):
    return F.leaky_relu(x, 0.01)


class Norm(nn.GroupNorm):
    """On a graphics card the numbers stay short: to make them long for this step and short again doubles the time."""

    def forward(self, x):
        if x.device.type != "cuda":
            return super().forward(x)
        with torch.autocast("cuda", enabled=False):
            return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


class Conv(nn.Module):
    def __init__(self, a, b, kernel=3, stride=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=bias)
        self.norm = Norm(b, b)  # every channel by itself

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
            [nn.Conv3d(1, stem, 3, padding=1, bias=False), Norm(stem, stem), nn.Identity()]
            + [nn.Conv3d(stem, stem, 3, padding=1, bias=False), Norm(stem, stem)]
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
        for part in self.modules():
            if isinstance(part, (nn.Conv2d, nn.ConvTranspose2d)):
                part.to(memory_format=ORDER)
            elif isinstance(part, nn.Conv3d) and device().type == "cpu":
                part.to(memory_format=torch.channels_last_3d)

    def forward(self, x):
        for conv, norm in (self.features[:2], self.features[3:]):
            x = _act(norm(conv(x)))
        share = torch.softmax(self.attention(x).float(), 2)
        # sum and maximum over the layers, one after the other: that is twice as fast as all at once
        total, most = x[:, :, 0] * share[:, :, 0], x[:, :, 0]
        for layer in range(1, x.shape[2]):
            total = total + x[:, :, layer] * share[:, :, layer]
            most = torch.maximum(most, x[:, :, layer])
        x, kept = _act(self.stem(torch.cat([total, most], 1).contiguous(memory_format=ORDER))), []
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
    """The network with its published weights, on the graphics card if there is one."""
    file = fetch(source)
    if file.suffix == ".safetensors":
        return studio.Studio(studio.tensors(file), short()).to(device())
    stored = torch.load(file, map_location="cpu", weights_only=True)
    if "state_dict" in stored:
        return volumetric.Reader(stored["state_dict"], short()).to(device())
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
    return network.eval().to(device())


@cache
def device():
    """Where the networks run: on a graphics card if PyTorch finds one it can use, else on the processor."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def streams():
    """How many blocks can be read at the same time, each by its own share of the threads.

    That takes two thirds of the time that one after the other takes, each by all threads.
    """
    threads = torch.get_num_threads()
    count = min(threads, STREAMS)
    torch.set_num_threads(threads // count)
    return count


@cache
def short():
    """Whether this processor is quicker with numbers of half the length (bfloat16), or the graphics card knows them.

    Then a network runs twice as fast with them. An older processor has to imitate them, and takes
    up to ninety times as long as with ordinary numbers.
    """
    if device().type == "cuda":
        return torch.cuda.is_bf16_supported()
    quickest = []
    for kind in (torch.float32, torch.bfloat16):
        x, weight, times = torch.ones(1, 64, 64, 64, dtype=kind), torch.ones(64, 64, 3, 3, dtype=kind), []
        for _ in range(5):
            start = time.perf_counter()
            F.conv2d(x, weight)
            times.append(time.perf_counter() - start)
        quickest.append(min(times))
    return quickest[1] < quickest[0]


def contrast(block, holes=False):
    """A block of the scan by its own median and spread, without its darkest and brightest hundredth.

    holes: places without a scan, which are 0, stay 0 and have no say in the rest
    """
    count = np.bincount(block.ravel(), minlength=256)
    if holes and count[1:].any():
        count[0] = 0
    grey = np.arange(256, dtype=np.float32)
    grey = np.clip(grey, *(np.float32(_quantile(grey, count, share)) for share in (0.01, 0.99)))
    middle = _quantile(grey, count, 0.5)
    away = np.abs(grey - middle)
    order = np.argsort(away, kind="stable")
    spread = 1.4826 * _quantile(away[order], count[order], 0.5)
    if spread <= 1e-6:
        spread = max(np.sqrt(np.cov(grey, fweights=count, ddof=0)), 1e-6)
    grey = (grey - middle) / np.float32(spread)
    if holes:
        grey[0] = 0
    return grey.astype(np.float32)[block]


def _quantile(values, count, share):
    """The quantile of numbers of which each of these rising values comes so many times."""
    below = np.cumsum(count)
    place = share * (below[-1] - 1)
    first, second = (values[np.searchsorted(below, min(int(place) + k, below[-1] - 1), "right")] for k in (0, 1))
    return first + (second - first) * (place - int(place))


def read(network, layers, stride=None):
    """Ink in a stack of layers, the outermost first: 0 for bare papyrus, 1 for ink.

    Patches overlap, by half if no stride is given; their middle counts most.
    """
    place = device()
    patch, rim = network.patch, getattr(network, "rim", 0)  # rim: pixels around a patch that get no answer
    batch = 4 if patch <= 256 else 1  # patches that are read at once: together they are a little faster
    if place.type == "cuda" and isinstance(network, Network):
        batch *= 4  # the two others see the layers as a volume, which takes much more memory
    inner = patch - 2 * rim
    grey = getattr(network, "grey", None) or (lambda block: contrast(block, network.holes))
    stride = stride or patch // 2
    height, width = layers.shape[1:]
    layers = np.pad(layers, ((0, 0), (0, max(0, inner - height)), (0, max(0, inner - width))))
    layers = np.pad(layers, ((0, 0), (rim, rim), (rim, rim)), "symmetric")
    ends = [n - patch for n in layers.shape[1:]]
    corners = [
        (y, x)
        for y in sorted({*range(0, ends[0], stride), ends[0]})
        for x in sorted({*range(0, ends[1], stride), ends[1]})
    ]
    cut = lambda y, x: layers[:, y : y + patch, x : x + patch]
    enough = FILLED * min(patch, type(network).patch) ** 2  # pixels; no more for patches larger than in training
    corners = [c for c in corners if (cut(*c)[len(layers) // 2] > 0).sum() > enough]
    window = np.maximum(np.outer(np.hanning(inner), np.hanning(inner)), 0.02).astype(np.float32)
    total, weight = np.zeros((2,) + tuple(n + inner for n in ends), np.float32)
    with torch.inference_mode(), torch.autocast(place.type, dtype=torch.bfloat16, enabled=short()):
        for k in range(0, len(corners), batch):
            blocks = [grey(cut(*c))[: network.layers] for c in corners[k : k + batch]]
            blocks = np.stack(blocks)[:, None]
            answer = torch.sigmoid(network(torch.from_numpy(blocks).to(place)).float()).cpu().numpy()
            for (y, x), part in zip(corners[k : k + batch], answer):
                total[y : y + inner, x : x + inner] += part * window
                weight[y : y + inner, x : x + inner] += window
    ink = np.where(weight > 0, total / np.maximum(weight, 1e-6), BLANK)
    return np.clip((ink - BLANK) / (FULL - BLANK), 0, 1)[:height, :width]
