"""Studio, the ink detector behind the First Letters of PHerc. 211, for scans of about 9.4 micrometres.

The weights are by Priyank Aranke (https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt,
release studio-softloss-20261023) and under CC BY-NC 4.0. The network, a 3D U-Net, is written again here
as plain functions over them, and the file is read as numbers: nothing in it can run.

It sees 1.2 mm of the papyrus at a time, less than half a letter, so it cannot make one up. And it is
slow: four minutes for a square centimetre on four processor cores.
"""

import json
from math import gcd

import numpy as np
import torch
from torch.nn import functional as F

BRIGHTEST = 200  # grey values above it count as this one
KINDS = {"F32": "<f4", "F16": "<f2"}


def tensors(file):
    """The numbers in a file of the kind safetensors, by their names."""
    raw = np.memmap(file, np.uint8, "r")
    start = 8 + int(raw[:8].view("<u8")[0])
    found = {}
    for name, entry in json.loads(raw[8:start].tobytes()).items():
        if name != "__metadata__":
            a, b = (start + n for n in entry["data_offsets"])
            values = raw[a:b].view(KINDS[entry["dtype"]]).astype(np.float32)
            found[name] = torch.from_numpy(values.reshape(entry["shape"]))
    return found


class Studio:
    """Sixteen layers of 128 x 128 pixels, the outermost first, to one picture of the ink on the middle 96 x 96."""

    layers, patch, rim = 16, 128, 16

    def __init__(self, weights, short=False):
        self.share = torch.softmax(weights["depth_logits"], 0)  # of every layer in the answer
        # short: the weights of the convolutions in half the length, as they are multiplied
        self.weights = {k: v.bfloat16() if short and v.ndim == 5 else v for k, v in weights.items()}
        self.weights = {
            k: v.to(memory_format=torch.channels_last_3d) if v.ndim == 5 else v for k, v in self.weights.items()
        }

    def to(self, device):
        self.weights, self.share = {k: v.to(device) for k, v in self.weights.items()}, self.share.to(device)
        return self

    @staticmethod
    def grey(block):
        """What it is given of the scan: no contrast of its own for every patch."""
        return np.minimum(block, BRIGHTEST).astype(np.float32) / 255

    def conv(self, name, x, stride=1):
        weight = self.weights[f"{name}.weight"]
        return F.conv3d(x, weight, self.weights.get(f"{name}.bias"), stride, [n // 2 for n in weight.shape[2:]])

    def step(self, name, norm, conv, x, stride=1):
        """Normalised, bent, and through a convolution."""
        shift = self.weights[f"{name}.{norm}.bias"]
        y = F.group_norm(x, gcd(32, len(shift)), self.weights[f"{name}.{norm}.weight"], shift)
        return self.conv(f"{name}.{conv}", F.silu(y, inplace=True), stride)

    def chain(self, name, x):
        """Blocks that each add something to what they are given."""
        count = len({k[len(name) + 1 :].split(".")[0] for k in self.weights if k.startswith(f"{name}.")})
        for i in range(count):
            block = f"{name}.{i}.branch"
            x = x + self.step(block, 3, 6, self.step(block, 0, 2, x))
        return x

    def __call__(self, x):
        """x: patch, 1, layer, row, column; the answer has no layers and is not yet squeezed into 0 to 1"""
        x = self.chain("enc.0", self.conv("stem", x.contiguous(memory_format=torch.channels_last_3d)))
        kept = []
        for i in range(4):
            kept.append(x)
            x = self.chain(f"enc.{i + 1}", self.step(f"down.{i}", 0, 2, x, (2 if i else 1, 2, 2)))
        for i, side in enumerate(reversed(kept)):
            x = F.interpolate(x.float(), size=side.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([self.conv(f"up.{i}", x.to(side.dtype)), side], 1)
            x = self.chain(f"dec.{i}", self.step(f"fuse.{i}", 0, 2, x))
        x = self.step("head", 0, 2, x)[:, 0].float()
        rim = slice(self.rim, -self.rim)
        return (x * self.share[:, None, None]).sum(1)[:, rim, rim]
