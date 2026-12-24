"""Do the numbers of a count stay the same along the scroll?

A winding runs from one end of the scroll to the other, so its number may not change on the way. In a
scroll that is whole the first and the last number are about the same at all heights, and so is the
number at some distance from the axis. Where they jump or drift, the count has lost its way: in crushed
papyrus, or around an axis that is not in the middle of the innermost winding.

    python bench/heights.py OUT [--step 1152]

For every stretch of the scroll this prints how many crossings have a number, the numbers below which
0.1, 1, 50, 99 and 99.9 percent of them lie, and the usual number in rings around the axis.
"""

import argparse
from pathlib import Path

import numpy as np

from sheetwalk import links, store
from sheetwalk.inputs import RAYS
from sheetwalk.numbering import NONE
from sheetwalk.volumes import Axis

SHARES = (0.1, 1, 50, 99, 99.9)
RING, FEW = 400, 50  # voxels between the rings, crossings without which there is nothing to say


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder made by `sheetwalk make`")
    parser.add_argument("--step", type=int, default=1152, help="voxels along the scroll")
    args = parser.parse_args()
    axis = Axis.read(args.out / "umbilicus.json")
    low, high, numbering = store.extent(args.out / RAYS)
    print(f"sense {numbering['spiral_outward_sense']}, once around the axis: {numbering['trial']['share']}")
    print(
        "height    crossings  "
        + "".join(f"{s:>6}%" for s in SHARES)
        + "   every "
        + str(RING)
        + " voxels from the axis"
    )
    below = total = 0
    for z in range(int(low[0]) // args.step * args.step, int(high[0]) + 1, args.step):
        rays = store.read(args.out / RAYS, (z, z + args.step))
        known, number = rays["winding"] != NONE, rays["winding"].astype(int)
        points = links.positions(rays)[0][known]
        number, away = number[known], np.linalg.norm(points[:, 1:] - axis(points[:, 0]), axis=1)
        below, total = below + (number < 1).sum(), total + len(number)
        if len(number) < FEW:
            continue
        rings = [
            number[(away >= r - RING / 4) & (away < r + RING / 4)] for r in range(RING // 2, int(away.max()), RING)
        ]
        rings = "".join(f"{np.median(n):6.0f}" if len(n) >= FEW else "     -" for n in rings)
        shares = "".join(f"{n:7.0f}" for n in np.percentile(number, SHARES))
        print(f"{z:6d} {len(number):12d}  {shares}   {rings}")
    print(f"{below / max(total, 1):.2%} of the crossings have a number below 1")


if __name__ == "__main__":
    main()
