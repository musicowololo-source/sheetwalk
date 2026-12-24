"""A table of all windings of some scrolls: how large each is, how much of it is sure, and where on it to begin.

    python bench/index.py PHerc0332 PHerc0813 ... > windings.csv

The arguments are folders made by `sheetwalk unroll` or unpacked from the release. There is one line for every winding:

cm2, sure_cm2            its papyrus, and how much of this has a confidence of 80 % or more
z_from, z_to             the slices between which it lies
place_share              of its surest place, 2 x 2 cm large: how much of that is papyrus with such a confidence
place_row, place_column  the middle of this place on the grid of the tifxyz surface
place_z                  the slice there. These three are empty where nothing is sure

    python bench/index.py --turn PHerc0211 [SURFACE ...]

In which order should one search a scroll for letters? This ranks all its papyrus by the share that is sure in the
2 x 2 cm around, and tells for a place that is known when it would have its turn. SURFACE is the address of a tifxyz
folder on which letters were read; without one it is every segment that has been published for the scroll.
"""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from traced import mesh, segments

from sheetwalk.inputs import read_surface
from sheetwalk.reading import places
from sheetwalk.volumes import Scroll

SURE = 80  # percent
PLACE = 2.0  # cm
NEAR = 14.0  # voxels between a surface and a point of a winding that lies on it, the points are 18 apart
FEW = 50  # points of a winding on a surface below which it does not count
COLUMNS = "scroll,winding,cm2,sure_cm2,z_from,z_to,place_share,place_row,place_column,place_z"


def look(place):
    """Of one winding: the slice of every point, its papyrus in cm2, where it is sure, and how much of the place
    around every point is, and how many points such a place is wide. What lies beyond the rim counts as nothing."""
    z, level = (tifffile.imread(place / f"{name}.tif") for name in ("z", "confidence"))
    area, sure = json.loads((place / "meta.json").read_text()).get("area_cm2", 0), (z > 0) & (level >= SURE)
    size = max(round(PLACE / (area / (z > 0).sum()) ** 0.5), 1) if area else 1
    return z, area, sure, uniform_filter(sure.astype(np.float32), size, mode="constant"), size


def line(place):
    z, area, sure, share, size = look(place)
    row, column = np.unravel_index(share.argmax(), share.shape)
    near = z[max(row - size // 2, 0) : row + size // 2 + 1, max(column - size // 2, 0) : column + size // 2 + 1]
    values = area, area * sure.sum() / (z > 0).sum(), z[z > 0].min(), z.max(), share.max()
    values = [f"{v:.{digits}f}" for v, digits in zip(values, (1, 1, 0, 0, 2))]
    return values + ([row, column, f"{np.median(near[near > 0]):.0f}"] if sure.any() else [""] * 3)


def turn(folder, addresses):
    found = [(url, mesh(url)) for url in addresses]
    found = found or [(name, mesh(url, scale)) for name, url, scale in segments(Scroll.named(folder.name))]
    trees, every, there = [cKDTree(m[np.isfinite(m[..., 0])]) for _, m in found], [], [[] for _ in found]
    for number, place in places(folder):
        z, _, _, share, _ = look(place)
        every.append(share[z > 0])
        points = read_surface(place)[0][z > 0]
        for tree, on in zip(trees, there):
            near = np.isfinite(tree.query(points, distance_upper_bound=NEAR)[0])
            if near.sum() >= FEW:
                on.append((number, every[-1][near]))
    every = np.sort(np.concatenate(every))
    for (name, _), on in zip(found, there):
        print(name)
        for number, share in on:
            before = 1 - np.searchsorted(every, np.median(share), "right") / len(every)
            print(f"  winding {number}, {len(share)} points: {before:.1%} of all papyrus is surer")


def main(arguments):
    if arguments[0] == "--turn":
        return turn(Path(arguments[1]), arguments[2:])
    print(COLUMNS)
    for folder in map(Path, arguments):
        for number, place in places(folder):
            print(folder.name, number, *line(place), sep=",", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
