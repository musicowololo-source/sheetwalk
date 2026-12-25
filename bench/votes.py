"""How far does a line of text stay on one of our windings? Judged by the patches of sheetvote.

[sheetvote](https://github.com/samvsnvsn/sheetvote) by samvsnvsn traces every place of a scroll about five times, and
keeps the patches on which the tracings agree. It knows nothing of windings, but it reads the same surface prediction as
sheetwalk: where that is wrong, both can be. This prints which share of the places on its patches has one of our
windings within 4 voxels, and how often two places on one patch lie on the same winding, by how far they are apart. In
brackets the same after every patch was moved by 10 to 60 voxels.

    curl -LO https://github.com/samvsnvsn/sheetvote/releases/download/patches-v1/PHerc0125_s2.zip
    python bench/votes.py PHerc0125 OUT PHerc0125_s2.zip

OUT is the folder made by `sheetwalk make` and `unroll`, or unpacked from the release, or one that turncount.py wrote.
Needs `pip install tifffile`.
"""

import argparse
import io
import zipfile
from itertools import pairwise
from pathlib import Path

import numpy as np
import tifffile
from atlas import SURE, lookup
from surfaces import THICK, elsewhere

from sheetwalk import volumes
from sheetwalk.inputs import facts

EVERY = 3  # nodes of a patch, they are 20 voxels apart
APART = 2, 4, 6, 10, 15, 25  # mm
TIMES = 6  # so many other places of its patch are compared with every place


def patches(file):
    """The places z, y, x on every patch."""
    with zipfile.ZipFile(file) as archive:
        for name in sorted(name[: -len("x.tif")] for name in archive.namelist() if name.endswith("/x.tif")):
            grid = [tifffile.imread(io.BytesIO(archive.read(f"{name}{axis}.tif")))[::EVERY, ::EVERY] for axis in "zyx"]
            grid = np.stack(grid, -1)
            yield grid[(grid > 0).all(-1)].astype(float)


def pairs(number):
    """For every place other ones of the same patch, drawn by lot."""
    first, last = (np.searchsorted(number, number, side) for side in ("left", "right"))
    random = np.random.default_rng(0)
    return np.tile(np.arange(len(number)), TIMES), np.concatenate([random.integers(first, last) for _ in range(TIMES)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll")
    parser.add_argument("out", type=Path)
    parser.add_argument("patches", type=Path)
    args = parser.parse_args()

    found = list(patches(args.patches))
    points, number = np.concatenate(found), np.repeat(np.arange(len(found)), [*map(len, found)])
    axis, sense = volumes.Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    one, other = pairs(number)
    millimetre = volumes.Scroll.named(args.scroll).facts["voxel_size_um"] / 1000
    apart = np.linalg.norm(points[one] - points[other], axis=1) * millimetre
    print(f"{args.scroll}: {len(found)} patches, {len(points)} places")
    shares = []
    for places in (points, elsewhere(points, number)):
        away, winding, sure = lookup(args.out, places, axis, sense)
        on, firm = away < THICK, sure >= SURE
        both, same = on[one] & on[other], np.abs(winding[one] - winding[other]) < 0.5
        shares.append([on.mean()])
        for wanted in (both, both & firm[one] & firm[other]):
            for low, high in pairwise(APART):
                here = wanted & (apart >= low) & (apart < high)
                shares[-1].append(same[here].mean() if here.any() else np.nan)
    shares = [f"{ours:.1%} ({chance:.0%})" for ours, chance in zip(*shares)]
    print(f"  {shares[0]} have a winding within {THICK:.0f} voxels")
    count = len(APART) - 1
    print(
        "  on the same winding, if so far apart: " + ", ".join(f"{low} to {high} mm" for low, high in pairwise(APART))
    )
    print("    all: " + ", ".join(shares[1 : 1 + count]))
    print(f"    where the confidence of both is {SURE} % or more: " + ", ".join(shares[1 + count :]))


if __name__ == "__main__":
    main()
