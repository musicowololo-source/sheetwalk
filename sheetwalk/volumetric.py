"""The 3D ink reader of Reader V5, for scans of 8 to 9.4 micrometres.

The weights are by Domenico Russo (https://huggingface.co/domenicor046/reader-v5) and under CC BY-NC
4.0. His model is a mixture; this is the part with four fifths of the vote, which takes the layers
around a sheet as a volume and not as a pile of pictures. It is written again here as plain
functions over the published weights, which are read as data: nothing in the file can run.

It takes four times as long as the flat detectors, 40 seconds for a square centimetre on four
processor cores, and shows more on papyrus that no detector was trained on.
"""

import torch
from torch.nn import functional as F

GROUPS = 16  # of channels that are normalised together, or the next smaller number that fits


class Reader:
    """Sixteen layers of 384 x 384 pixels, the outermost first, to one picture of ink."""

    layers, patch, holes = 16, 384, True

    def __init__(self, weights, short=False):
        kept = {k.removeprefix("volumetric."): v.float() for k, v in weights.items() if k.startswith("volumetric.")}
        # short: the weights of the convolutions in half the length, as they are multiplied
        self.weights = {k: v.bfloat16() if short and v.ndim > 3 else v for k, v in kept.items()}

    def to(self, device):
        self.weights = {k: v.to(device) for k, v in self.weights.items()}
        return self

    def conv(self, name, x, stride=1, pad=None):
        weight = self.weights[f"{name}.weight"]
        size = weight.shape[2:]
        pad = tuple(n // 2 for n in size) if pad is None else pad
        groups = x.shape[1] // weight.shape[1]
        run = F.conv3d if len(size) == 3 else F.conv2d
        return run(x, weight, self.weights.get(f"{name}.bias"), stride, pad, groups=groups)

    def norm(self, name, x, groups=GROUPS):
        groups = next(g for g in range(min(groups, x.shape[1]), 0, -1) if x.shape[1] % g == 0)
        return F.group_norm(x, groups, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"])

    def step(self, name, norm, conv, x, stride=1, pad=None):
        """Normalised, bent, and through a convolution."""
        return self.conv(f"{name}.{conv}", F.silu(self.norm(f"{name}.{norm}", x)), stride, pad)

    def blend(self, name, x, groups=GROUPS, stride=1):
        """The other way round: first the convolution."""
        return F.silu(self.norm(f"{name}.1", self.conv(f"{name}.0", x, stride), groups))

    def plain(self, name, x):
        return x + self.step(f"{name}.net", 3, 6, self.step(f"{name}.net", 0, 2, x))

    def wide(self, name, x):
        y = self.conv(f"{name}.pw1", self.norm(f"{name}.norm", self.conv(f"{name}.dw", x)))
        return x + self.weights[f"{name}.gamma"] * self.conv(f"{name}.pw2", F.gelu(y))

    def chain(self, name, block, x):
        count = len({k[len(name) + 1 :].split(".")[0] for k in self.weights if k.startswith(f"{name}.")})
        for i in range(count):
            x = block(f"{name}.{i}", x)
        return x

    def flat(self, name, x):
        """From layers to one picture: four heads choose the layer at every pixel, and tell where it was."""
        count, channels, depth, height, width = x.shape
        z = torch.linspace(-1, 1, depth, device=x.device)[None, None, :, None, None]
        at = z.expand(count, 1, depth, height, width).to(x.dtype)
        share = self.conv(f"{name}.attn_conv.3", self.blend(f"{name}.attn_conv", torch.cat([x, at, at * at], 1)))
        share = torch.softmax(share.float(), 2)
        heads = x.view(count, share.shape[1], -1, depth, height, width)
        chosen = (heads * share[:, :, None].to(x.dtype)).sum(3).reshape(count, channels, height, width)
        picture = self.blend(f"{name}.proj", torch.cat([chosen, x.amax(2)], 1))
        middle = (share * z).sum(2)
        spread = (share * (z - middle[:, :, None]) ** 2).sum(2)
        rough = (middle - F.avg_pool2d(middle, 5, 1, 2)).abs()
        right = F.pad(middle[..., 1:] - middle[..., :-1], (0, 1))
        down = F.pad(middle[..., 1:, :] - middle[..., :-1, :], (0, 0, 0, 1))
        shape = torch.cat([middle, spread, rough, (right**2 + down**2 + 1e-6).sqrt()], 1)
        return picture + self.conv(f"{name}.stats.3", self.blend(f"{name}.stats", shape, 4))

    def up(self, name, block, x, side):
        x = F.interpolate(x.float(), size=side.shape[-2:], mode="bilinear", align_corners=False)
        return self.chain(f"{name}.blocks", block, self.blend(f"{name}.fuse", torch.cat([x.to(side.dtype), side], 1)))

    def __call__(self, x):
        """x: patch, 1, layer, row, column; the answer has no layers and is not yet squeezed into 0 to 1"""
        stages = [self.blend("stem3d", x)]
        stages.append(self.chain("enc2", self.plain, self.conv("down2", stages[-1], 2)))
        for name in ("3", "4"):
            stages.append(self.chain(f"enc{name}", self.plain, self.step(f"down{name}", 0, 2, stages[-1], 2)))
        deep = self.step("down5", 0, 2, stages[-1], 2, (0, 1, 1)).squeeze(2)
        deep = self.chain("enc5_2d", self.wide, deep)
        x = self.up("dec5", self.wide, self.blend("down6", deep, stride=2), deep)
        for n in (4, 3, 2, 1):
            x = self.up(f"dec{n}", self.plain, x, self.flat(f"zpool{n}", stages[n - 1]))
        return self.step("head", 0, 2, x)[:, 0]
