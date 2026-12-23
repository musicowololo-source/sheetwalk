"""How well do unrolled windings cover the sheets of a scroll? Nothing traced by people is needed.

    python bench/cover.py PHerc0332 OUT
    python bench/cover.py PHercParis4 OUT --fit

Prints, for the windings in OUT and with --fit for the published spiral fit in the same place:

  on a sheet   share of the windings that lies within 4 voxels of the middle of a predicted sheet
  twice        share of the windings that lies within 4 voxels of another winding as well
  sheets met   share of all predicted sheets that have a winding within 4 voxels
  sure         share of the windings whose confidence is high enough for `sheetwalk patches`

Looked at are 24 slices of 32 voxels all along the scroll, or as far as the fit goes. The predicted
sheets of the third column are those that a ray of `make` crossed, whether or not the crossing
could be counted.
"""

import argparse
from pathlib import Path

import numpy as np
from surfaces import NEAR, THICK, Unrolled, fitted, heights, some

from sheetwalk import store
from sheetwalk.inputs import RAYS, facts
from sheetwalk.patches import SURE
from sheetwalk.unroll import FOLDER, nearest_sheet
from sheetwalk.volumes import Axis, Scroll, Window

SLABS, DEEP = 24, 32
MOST = 8_000  # points looked at in each


def crossings(folder, lo, hi):
    """Every place between two heights where a ray crossed a sheet."""
    rays = store.read(folder, (lo - 200, hi + 200))
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    points = rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray]
    return points[(points[:, 0] >= lo) & (points[:, 0] < hi)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll")
    parser.add_argument("out", type=Path, help="folder made by `sheetwalk make` and `sheetwalk unroll`")
    parser.add_argument("--fit", action="store_true", help="downloads 0.9 GB")
    parser.add_argument("--z", nargs=2, type=int, metavar=("FROM", "TO"), help="only these heights")
    args = parser.parse_args()
    axis, sense = Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    ours = Unrolled(args.out / FOLDER, axis, sense)
    judged = {"sheetwalk": ours} | ({"published fit": fitted(axis, sense)} if args.fit else {})
    low, high = heights(ours, args.fit, args.z)
    margin = int(THICK) + 8
    window = Window(Scroll.named(args.scroll), DEEP + 2 * margin, only="surface")
    seen = {name: ([], [], [], []) for name in judged}
    for z in np.linspace(low, high, SLABS, endpoint=False).astype(int):
        window.load(z - margin, z + DEEP + margin)
        mask, _ = window.view(z - margin, z + DEEP + margin)
        sheets = crossings(args.out / RAYS, z, z + DEEP)
        for name, between in judged.items():
            surfaces = between(z - NEAR, z + DEEP + NEAR)
            k = np.flatnonzero((surfaces.points[:, 0] >= z) & (surfaces.points[:, 0] < z + DEEP))
            k = k[some(len(k), MOST)]
            points, on, twice, met, sure = surfaces.points[k], *seen[name]
            way = nearest_sheet(mask, points[None].astype(float), surfaces.across[k][None].astype(float), THICK)
            on.append(np.isfinite(way[0]))
            twice.append(surfaces.nearest(points, surfaces.running[k])[0] < THICK)
            sure.append(surfaces.sure[k] >= SURE)
            met.append(surfaces.nearest(sheets[some(len(sheets), MOST)])[0] < THICK)
    print(f"{args.scroll}, z {low:.0f} to {high:.0f}, {len(ours.images)} windings")
    print("                on a sheet   twice   sheets met    sure")
    for name, shares in seen.items():
        on, twice, met, sure = (np.concatenate(s).mean() for s in shares)
        print(f"{name:14s} {on:11.1%} {twice:7.1%} {met:12.1%} " + (f"{sure:7.1%}" if sure else "      -"))


if __name__ == "__main__":
    main()
