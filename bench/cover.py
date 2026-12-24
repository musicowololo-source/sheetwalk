"""How well do unrolled windings cover the sheets of a scroll? Nothing traced by people is needed.

    python bench/cover.py PHerc0332 OUT
    python bench/cover.py PHercParis4 OUT --fit --ink

Prints, for the windings in OUT and with --fit for the published spiral fit in the same place:

  on a sheet   share of the windings that lies within 4 voxels of the middle of a predicted sheet
  twice        share of the windings that lies within 4 voxels of another winding as well
  sheets met   share of all predicted sheets that have a winding within 4 voxels
  sure         share of the windings whose confidence is high enough for `sheetwalk patches`
  ink met      with --ink: share of the ink in the published 3D ink map that has a winding within 4 voxels,
               within 6 and within 10

The second line of each says what chance alone would give: the same shares after every single point has been moved by
10 to 60 voxels in a random direction across the scroll.

Looked at are 24 slices of 32 voxels all along the scroll, or as far as the fit goes. The predicted
sheets of the third column are those that a ray of `make` crossed, whether or not the crossing
could be counted.
"""

import argparse
from pathlib import Path

import numpy as np
from surfaces import NEAR, THICK, Unrolled, elsewhere, fitted, heights, some

from sheetwalk import reading, store
from sheetwalk.inputs import RAYS, facts
from sheetwalk.patches import SURE
from sheetwalk.unroll import FOLDER, nearest_sheet
from sheetwalk.volumes import Axis, Scroll, Window

SLABS, DEEP = 24, 32
MOST = 8_000  # points looked at in each
STRONG, AWAY = 100, (THICK, 6, 10)  # of 255: what counts as ink; voxels from it to a winding


def crossings(folder, lo, hi):
    """Every place between two heights where a ray crossed a sheet."""
    rays = store.read(folder, (lo - 200, hi + 200))
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    points = rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray]
    return points[(points[:, 0] >= lo) & (points[:, 0] < hi)]


def inked(chunks, lo, hi):
    """Places with ink between two heights, and none if there is no map."""
    if chunks is None:
        return np.zeros((0, 3))
    size = np.array(chunks.array.shape)
    low, high = (int(z / chunks.scale) for z in (lo, hi))
    found = np.argwhere(chunks.box([low, 0, 0], [high, *size[1:].tolist()]) >= STRONG)
    return (found[some(len(found), MOST)] + [low + 0.5, 0.5, 0.5]) * chunks.scale - 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll")
    parser.add_argument("out", type=Path, help="folder made by `sheetwalk make` and `sheetwalk unroll`")
    parser.add_argument("--fit", action="store_true", help="downloads 0.9 GB")
    parser.add_argument("--ink", action="store_true", help="reads 10 GB; there is a map for PHerc. Paris 4 only")
    parser.add_argument("--z", nargs=2, type=int, metavar=("FROM", "TO"), help="only these heights")
    args = parser.parse_args()
    axis, sense = Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    ours = Unrolled(args.out / FOLDER, axis, sense)
    judged = {"sheetwalk": ours} | ({"published fit": fitted(axis, sense)} if args.fit else {})
    low, high = heights(ours, args.fit, args.z)
    margin = int(THICK) + 8
    scroll = Scroll.named(args.scroll)
    window = Window(scroll, DEEP + 2 * margin, only="surface")
    ink_map = reading.mapped(scroll, scroll.facts["ink_map"], 20) if args.ink else None
    seen = {name: ([], [], [], [], []) for name in judged}
    chance = {name: ([], [], []) for name in judged}
    for z in np.linspace(low, high, SLABS, endpoint=False).astype(int):
        window.load(z - margin, z + DEEP + margin)
        mask, _ = window.view(z - margin, z + DEEP + margin)
        sheets, ink = crossings(args.out / RAYS, z, z + DEEP), inked(ink_map, z, z + DEEP)
        for name, between in judged.items():
            surfaces = between(z - NEAR, z + DEEP + NEAR)
            k = np.flatnonzero((surfaces.points[:, 0] >= z) & (surfaces.points[:, 0] < z + DEEP))
            k = k[some(len(k), MOST)]
            on, twice, met, sure, near = seen[name]
            points, across = surfaces.points[k].astype(float), surfaces.across[k][None].astype(float)
            crossed = sheets[some(len(sheets), MOST)]
            twice.append(surfaces.nearest(points, surfaces.running[k])[0] < THICK)
            sure.append(surfaces.sure[k] >= SURE)
            for move, (found, reached, close) in ((lambda p: p, (on, met, near)), (elsewhere, chance[name])):
                found.append(np.isfinite(nearest_sheet(mask, move(points)[None], across, THICK)[0]))
                reached.append(surfaces.nearest(move(crossed))[0] < THICK)
                close.append(surfaces.nearest(move(ink))[0])
    print(f"{args.scroll}, z {low:.0f} to {high:.0f}, {len(ours.images)} windings")
    print("                on a sheet   twice   sheets met    sure" + "         ink met" * args.ink)
    for name, (on, twice, met, sure, near) in seen.items():
        share = lambda parts: f"{np.concatenate(parts).mean():.1%}"
        inks = lambda near: "".join(f"{(np.concatenate(near) < away).mean():7.1%}" for away in AWAY) if args.ink else ""
        firm = share(sure) if np.concatenate(sure).any() else "-"
        print(f"{name:14s} {share(on):>11s} {share(twice):>7s} {share(met):>12s} {firm:>7s} " + inks(near))
        on, met, near = chance[name]
        print(f"{'  by chance':14s} {share(on):>11s} {'-':>7s} {share(met):>12s} {'-':>7s} " + inks(near))


if __name__ == "__main__":
    main()
