"""How true to scale are the windings? And lay those flat anew that an earlier version has unrolled.

    python bench/flatten.py OUT [--again | --pieces]

OUT is the folder made by `sheetwalk unroll`. This prints which share of the papyrus is stretched or squeezed on the
grid of its winding by more than 10, 25 and 50 %, in the direction in which that is worst, for all of it and for where
the confidence is high. With --again the windings are first laid flat as `unroll` does it now. With --pieces they are
taken to be flat already, and only the loose pieces of torn ones are put where they belong.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from sheetwalk import reading, rigid, volumes
from sheetwalk.inputs import facts, read_surface, scan, write_surface
from sheetwalk.unroll import turns

OFF = 1.1, 1.25, 1.5
SURE = 80  # percent


def stretched(points, step, level):
    """Squares of the grid that are stretched or squeezed by more than each of OFF, and how many there are at all."""
    up, along = ((np.diff(points, axis=k)[: len(points) - 1, : points.shape[1] - 1] / step) for k in (0, 1))
    a, b, c = ((one * other).sum(-1) for one, other in ((up, up), (up, along), (along, along)))
    apart = np.sqrt((a - c) ** 2 + 4 * b**2)
    longest, shortest = (np.sqrt(np.maximum((a + c + way * apart) / 2, 1e-6)) for way in (1, -1))
    worst, sure = np.maximum(longest, 1 / shortest), level[:-1, :-1] >= SURE
    return np.array(
        [[(worst[k] > off).sum() for off in OFF] + [np.isfinite(worst[k]).sum()] for k in (sure | True, sure)]
    )


def look(place, again, pieces):
    points, step = read_surface(place)
    level = tifffile.imread(place / "confidence.tif")
    if again or pieces:
        top = place.parents[1]
        axis, sense = volumes.Axis.read(top / "umbilicus.json"), facts(top)["spiral_outward_sense"]
        points, level = rigid.lay_flat(points, step, level[..., None], turns(points, axis, sense), pieces)
        level = np.nan_to_num(level[..., 0]).clip(0, 100).round().astype(np.uint8)
        scroll = facts(top)
        about = scan(volumes.catalog().get(scroll["name"], {}))
        name = f"{scroll['name']}_{place.name}"
        write_surface(place, points, name, step, scroll.get("voxel_size_um"), about, confidence=level)
    return stretched(points, step, level), json.loads((place / "meta.json").read_text()).get("area_cm2", 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    way = parser.add_mutually_exclusive_group()
    way.add_argument("--again", action="store_true")
    way.add_argument("--pieces", action="store_true")
    args = parser.parse_args()

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        found = list(pool.map(lambda place: look(place[1], args.again, args.pieces), reading.places(args.out)))
    for name, (*off, whole) in zip(
        ("all of it", f"where the confidence is {SURE} % or more"), sum(f[0] for f in found)
    ):
        shares = ", ".join(f"{n / max(whole, 1):.1%} by more than {k - 1:.0%}" for n, k in zip(off, OFF))
        print(f"{name}: off scale {shares}")
    print(f"{len(found)} windings, {sum(f[1] for f in found):.0f} cm2 of papyrus")


if __name__ == "__main__":
    main()
