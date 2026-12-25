"""How many windings lie between the same two places, by two sets of windings and by the rays of a winding model?

    python bench/turncount.py PHerc0125 OUT THEIRS
    python bench/counts.py OUT THEIRS STORE

This is for a scroll on which nobody has counted: it does not tell who is right, only how far apart the counts are.
OUT and THEIRS are two sets of windings of the same scroll in the form of the release. STORE is the folder
`winding_inference` of a store of rays, such as those that ToukoUrsin has read from the team's winding model of
December (https://github.com/ToukoUrsin/wsm-v3-bridge, in its release).

On every 40th ray all pairs of sheets are taken which lie within 4 voxels of a winding of both sets, 2 to 8 windings
apart by the first. For every ten windings of the first this prints what the second set and the rays count between
such places for each winding of the first, and at the end what that makes over all these windings.
"""

import sys
from pathlib import Path

import numpy as np
from surfaces import THICK, Unrolled, look

from sheetwalk import store
from sheetwalk.inputs import facts
from sheetwalk.unroll import FOLDER
from sheetwalk.volumes import Axis

EVERY = 40  # rays
APART = 2, 8  # windings between the two places of a pair, by the first set
MOST = 9  # sheets of a ray between the two places
FEW = 1000  # pairs for ten windings below which nothing is said


def main(first, second, root):
    rays = store.read(root)
    begin, end = rays["offsets"][:-1:EVERY], rays["offsets"][1::EVERY]
    ray = np.repeat(np.arange(len(begin)), end - begin)
    at = np.concatenate([np.arange(a, b) for a, b in zip(begin, end)])
    points = rays["origin"][::EVERY][ray] + rays["step"][::EVERY][ray] * rays["t"][at][:, None].astype(float)
    pairs = [np.flatnonzero(ray[k:] == ray[:-k]) + [[0], [k]] for k in range(1, MOST + 1)]
    inner, outer = np.concatenate(pairs, 1)

    near, running = np.ones(len(points), bool), []
    for folder in (first, second):
        axis, sense = Axis.read(folder / "umbilicus.json"), facts(folder)["spiral_outward_sense"]
        across, number, _ = look(Unrolled(folder / FOLDER, axis, sense), points)
        near &= across < THICK
        running.append(number)
    ours, theirs = (np.abs(np.round(number[outer] - number[inner])) for number in running)
    model = np.abs(rays["level"][at][outer].astype(int) - rays["level"][at][inner])
    winding = np.minimum(running[0][inner], running[0][outer])
    asked = near[inner] & near[outer] & (ours >= APART[0]) & (ours <= APART[1])

    print("by the first set       pairs   second set   rays")
    total = np.zeros(3)
    for ten in range(0, int(winding.max()) + 1, 10):
        these = asked & (winding >= ten) & (winding < ten + 10)
        if these.sum() >= FEW:
            share = np.array([c[these].sum() / ours[these].sum() for c in (ours, theirs, model)])
            total += 10 * share
            print(f"windings {ten:3d} to {ten + 9:3d} {these.sum():9d}      {share[1]:.3f}     {share[2]:.3f}")
    print("over all of these: {:.0f}, {:.0f} and {:.0f} windings".format(*total))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
