"""Judge unrolled windings by what people traced on the same papyrus.

Whatever people traced, a patch of a surface or a fibre, runs on one sheet. So one and the same
unrolled winding has to lie on it from end to end, and the next one where it has come around the
axis. This looks up the winding at every traced point, and prints which share of all points has

  on it      a winding within 4 voxels: it is on the same sheet
  and right  and that winding is the right one: the one that most of this patch or fibre is on
  nearest    how often the nearest winding is the right one, even if it is up to 20 voxels away

Windings lie so close together that a point put anywhere has often one within 4 voxels. So all patches, fibres and
strips are judged a second time, each moved as a whole by 10 to 60 voxels in a random direction across the scroll:
what they show then is what chance alone would give.

The weights of sheetwalk were chosen on some slices of PHerc. Paris 4, so the others are also judged
without them.

The windings come with a confidence. So this also prints how many of the points on a winding are
right if one keeps only the surest of them, what the confidence is on average, and how often a
right point has a higher one than a wrong point (AUC).

    python bench/surfaces.py PHercParis4 OUT --people --fit [--also NAME=FOLDER ...]
    python bench/surfaces.py PHerc0139 OUT --segments

--people    the verified patches and the fibres of PHerc. Paris 4, and strips of points clicked along
            one sheet
--fit       judge the published spiral fit ("generation 19") in the same way, at the heights it has. It
            had these patches and fibres among its inputs, but not the strips. sheetwalk never reads
            any of them
--also      judge other windings, too, such as those in the folder `meshes/fitted` that a spiral fit writes
--segments  all segments published for this scroll. Each is judged like a patch. Those named after
            their winding (w023, w024, ...) continue each other, so they are judged together: right
            is what fits to one shift between their numbers and ours. Where two of them run on the
            same sheet they contradict each other, and those points are left out
"""

import argparse
import re
from pathlib import Path

import numpy as np
import tifffile
from rows import TUNED, Fit, fit_images
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from segments import chained, follow, majority
from traced import fibres, mesh, patches, segments, strips

from sheetwalk.inputs import facts
from sheetwalk.numbering import angles
from sheetwalk.unroll import FOLDER
from sheetwalk.volumes import Axis, Scroll

NEAR, THICK = 20.0, 4.0  # voxels across the sheet
BESIDE = 15.0  # voxels along the sheet between a point and the vertex that speaks for it
FEW = 10  # points on a sheet without which a patch or fibre has no right winding
MOVED = 10.0, 60.0  # voxels by which something is moved to see what chance alone would give
MOST = 2_000_000  # points that are looked at
SLAB = 600  # voxels along the scroll that are in memory at once
SUREST = (1.0, 0.9, 0.8, 0.7, 0.5, 0.3)  # shares of the points that are kept, the surest ones


class Surfaces:
    """Vertices of all windings, with the way across the sheet, the winding as a running number and the confidence."""

    def __init__(self, points, across, running, axis, sense, sure=None):
        self.points, self.across, self.running = points, across, running
        self.sure = np.zeros(len(points)) if sure is None else sure
        self.axis, self.sense, self.tree = axis, sense, cKDTree(points)

    def turn(self, points):
        return angles(points, self.axis, self.sense) / (2 * np.pi)

    def nearest(self, points, skip=None):
        """The nearest winding of each point: distance across the sheet, running number there, vertex."""
        away, i = self.tree.query(points, k=12, distance_upper_bound=NEAR + 6, workers=-1)
        none = ~np.isfinite(away)
        i[none] = 0
        across = np.abs(((points[:, None] - self.points[i]) * self.across[i]).sum(-1))
        none |= away**2 - across**2 > BESIDE**2
        if skip is not None:
            none |= np.abs(self.running[i] - skip[:, None]) < 0.5
        across[none] = np.inf
        best = across.argmin(1)[:, None]
        i, across = (np.take_along_axis(a, best, 1)[:, 0] for a in (i, across))
        aside = self.turn(points) - self.turn(self.points[i])
        return across, self.running[i] + aside - np.round(aside), i


def vertices(mesh_, axis, sense):
    """Of one mesh: points, way across the sheet and turns along it, where it has all three, and where that is."""
    there = np.isfinite(mesh_).all(-1)
    if min(there.shape) < 2:
        there[:] = False
        return mesh_[there], mesh_[there], np.zeros(0), there
    turns = np.full(there.shape, np.nan)
    turns[there] = angles(mesh_[there], axis, sense) / (2 * np.pi)
    turns = follow(turns)
    across = np.cross(np.gradient(mesh_, axis=0), np.gradient(mesh_, axis=1))
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    good = np.isfinite(across).all(-1) & np.isfinite(turns)
    return mesh_[good], across[good], turns[good], good


class Unrolled:
    """A folder of windings, one tifxyz folder each. Called with two heights, gives the surfaces between them."""

    def __init__(self, folder, axis, sense):
        self.axis, self.sense, self.images, self.sure, self.heights = axis, sense, {}, {}, {}
        for place in sorted(folder.glob("w[0-9]*[0-9]")):
            number = int(place.name[1:])
            self.images[number] = [tifffile.memmap(place / f"{n}.tif", mode="r") for n in "zyx"]
            if (place / "confidence.tif").exists():
                self.sure[number] = tifffile.memmap(place / "confidence.tif", mode="r")
            z = np.where(self.images[number][0] > 0, self.images[number][0], np.nan)
            self.heights[number] = np.nanmin(z, 1), np.nanmax(z, 1)
        self.z_range = (
            min(np.nanmin(low) for low, _ in self.heights.values()) + NEAR,
            max(np.nanmax(high) for _, high in self.heights.values()) - NEAR,
        )

    def parts(self, lo, hi):
        """The rows of all windings between two heights: number, points with NaN where there are none, confidence."""
        for number, (low, high) in self.heights.items():
            rows = np.flatnonzero((high >= lo) & (low < hi))
            if len(rows) > 1:
                rows = slice(rows[0], rows[-1] + 1)
                points = np.stack([image[rows] for image in self.images[number]], -1)
                points[(points <= 0).any(-1)] = np.nan
                yield number, points, self.sure[number][rows] if number in self.sure else np.zeros(points.shape[:2])

    def __call__(self, lo, hi):
        parts = []
        for number, points, sure in self.parts(lo, hi):
            points, across, turns, good = vertices(points, self.axis, self.sense)
            if len(points):
                # a winding goes on for a little after it has come around, there it is the next one
                parts.append((points, across, number + turns - np.round(np.median(turns) - 0.5), sure[good]))
        if not parts:  # between two heights with windings there may be some without: a point far from everything
            parts = [(np.full((1, 3), -1e6), np.ones((1, 3)), np.zeros(1), np.zeros(1))]
        *found, sure = (np.concatenate(p) for p in zip(*parts))
        return Surfaces(*found, self.axis, self.sense, sure)


def fitted(axis, sense):
    """The same for the published spiral fit of PHerc. Paris 4."""

    def between(lo, hi):
        fit = Fit(axis, (lo, hi))
        surfaces = Surfaces(fit.points, fit.across, fit.winding, axis, sense)
        surfaces.running = fit.winding + surfaces.turn(fit.points)
        return surfaces

    return between


def heights(ours, fit, asked=None):
    """The heights that are looked at: those of our windings, and with the published fit only as far as it goes."""
    low, high = ours.z_range
    if asked:
        low, high = max(low, asked[0]), min(high, asked[1])
    if fit:
        z = fit_images()[2]
        low, high = max(low, z[z > 0].min() + NEAR), min(high, z.max() - NEAR)
    return low, high


def look(between, points, skip=None):
    """Distance to the nearest winding, its running number and its confidence, for points all along a scroll."""
    across, running, sure = np.full(len(points), np.inf), np.zeros(len(points)), np.zeros(len(points))
    slab = (points[:, 0] // SLAB).astype(int)
    for s in np.unique(slab):
        inside = np.flatnonzero(slab == s)
        surfaces = between(points[inside, 0].min() - NEAR, points[inside, 0].max() + NEAR)
        for k in np.array_split(inside, len(inside) // 50_000 + 1):
            across[k], running[k], i = surfaces.nearest(points[k], None if skip is None else skip[k])
            sure[k] = surfaces.sure[i]
    return across, running, sure


HEAD = f"{'':28s}   points   on it   and right   nearest"


def judged(across, offset, group, reach=THICK):
    """Which points have a winding within reach that is the right one, and which could be judged at all."""
    order = np.argsort(group, kind="stable")
    right, asked = np.zeros(len(across), bool), np.zeros(len(across), bool)
    for k in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        k = k[across[k] < reach]
        if len(k) >= FEW:
            right[k], asked[k] = offset[k] == majority(offset[k])[0], True
    return right, asked


def share(name, across, offset, group):
    """Print the three shares, of all points together."""
    shares = [judged(across, offset, group, reach)[0].mean() for reach in (THICK, NEAR)]
    print(f"{name:28s} {len(across):8d} {(across < THICK).mean():7.1%} {shares[0]:11.1%} {shares[1]:9.1%}")


def surest(lines):
    """Print how many are right among the surest points on a winding. lines: name, confidence, right, asked."""
    lines = [(name, sure[asked], right[asked]) for name, sure, right, asked in lines if sure[asked].any()]
    if lines:
        print(f"\n{'right, if one keeps':28s}   points " + " ".join(f"{s:6.0%}" for s in SUREST) + "   sure  AUC")
    for name, sure, right in lines:
        kept = right[np.argsort(-sure, kind="stable")]
        shares = " ".join(f"{kept[: int(np.ceil(s * len(kept)))].mean():6.1%}" for s in SUREST)
        rank = rankdata(sure)
        order = (rank[right].mean() - (right.sum() + 1) / 2) / max((~right).sum(), 1)
        print(f"{name:28s} {len(sure):8d} {shares} {sure.mean():5.0f}% {order:.2f}")


def some(count, most=MOST):
    """Which of so many points are looked at."""
    return np.sort(np.random.default_rng(0).permutation(count)[:most])


def elsewhere(points, group=None):
    """The points somewhere else: each group moved as a whole in a random direction across the scroll, or each point."""
    number = np.arange(len(points)) if group is None else np.unique(group, return_inverse=True)[1]
    chance = np.random.default_rng(1)
    count = number.max(initial=0) + 1
    far, way = chance.uniform(*MOVED, count), chance.uniform(0, 2 * np.pi, count)
    return points + np.stack([0 * far, far * np.sin(way), far * np.cos(way)], -1)[number]


def chain(parts, ours, axis, sense):
    """Judge surfaces that continue each other: number of the winding, points, way across, turns."""
    ends = [np.percentile(turns, (0.5, 99.5)) for *_, turns in parts]
    shifts = chained([(part[0], None, None, *end) for part, end in zip(parts, ends)])
    points, across = (np.concatenate([p[k] for p in parts]) for k in (1, 2))
    turns = np.concatenate([p[3] + shift for p, shift in zip(parts, shifts)])

    def theirs(lo, hi):
        k = (points[:, 0] >= lo) & (points[:, 0] < hi)
        return Surfaces(points[k], across[k], turns[k], axis, sense)

    k, kept = some(len(points)), []
    twice = look(theirs, points[k], skip=turns[k])[0] < THICK
    print(f"{len(parts)} surfaces, w{parts[0][0]:03d} to w{parts[-1][0]:03d}, {len(k)} points")
    print(f"left out: {twice.mean():.1%}, on which two of the surfaces run")
    number = np.repeat(np.arange(len(parts)), [len(p[1]) for p in parts])[k]
    for name, places in (("these surfaces", points[k]), ("by chance", elsewhere(points[k], number))):
        away, running, sure = look(ours, places)
        on, off = away < THICK, np.round(running - turns[k])
        asked = on & ~twice
        off = np.abs(off[asked] - majority(off[asked])[0])
        print(f"{name}: near a winding {(away < NEAR).mean():.1%}, on it {on.mean():.1%}")
        print(f"  of those on it: right {(off == 0).mean():.1%}, right within one winding {(off <= 1).mean():.1%}")
        kept.append((name, sure[asked], off == 0, np.ones(len(off), bool)))
    surest(kept[:1])


def judge_traced(judges, axis, sense, z_range):
    """Judge windings by the patches, fibres and strips of PHerc. Paris 4."""
    found = [vertices(m, axis, sense)[:3:2] for m in patches(z_range) if min(m.shape[:2]) > 1]
    group = np.repeat(np.arange(len(found)), [len(p) for p, _ in found])
    points, turns = (np.concatenate(part) for part in zip(*found))
    k = np.flatnonzero((points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1]))
    k = k[some(len(k))]
    traced = dict(patches=(group[k], points[k], turns[k]), fibres=fibres(axis, z_range), strips=strips(axis, z_range))
    traced = {name: what for name, what in traced.items() if len(what)}
    print(", ".join(f"{len(np.unique(what[0]))} {name}" for name, what in traced.items()))
    print(f"\n{HEAD}")
    kept = []
    for title, between in judges.items():
        for name, (group, points, turns) in traced.items():
            across, running, sure = look(between, points)
            offset = np.round(running - turns)
            share(f"{name}, {title}", across, offset, group)
            fresh = (points[:, 0] < TUNED[0]) | (points[:, 0] >= TUNED[1])
            if fresh.any() and not fresh.all():
                share("  outside the tuned slices", across[fresh], offset[fresh], group[fresh])
            kept.append((f"{name}, {title}", sure, *judged(across, offset, group)))
            across, running, _ = look(between, elsewhere(points, group))
            share("  by chance", across, np.round(running - turns), group)
    surest(kept)


def judge_segments(judges, scroll, axis, sense, z_range):
    """Judge windings by all published segments of a scroll."""
    parts, numbered = [], []
    for name, url, scale in segments(scroll):
        points, across, turns, _ = vertices(mesh(url, scale), axis, sense)
        inside = (points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1])
        if inside.any():
            parts.append((name.split("-", 1)[1], points[inside], across[inside], turns[inside]))
            if number := re.match(r"w(\d+)(_|$)", parts[-1][0]):
                numbered.append((int(number[1]), *parts[-1][1:]))
    whole = f"all {len(parts)} segments"
    group = np.repeat(np.arange(len(parts)), [len(p[1]) for p in parts])
    points, turns = (np.concatenate([p[k] for p in parts]) for k in (1, 3))
    k = some(len(points))
    group, points, turns = group[k], points[k], turns[k]
    for title, between in judges.items():
        across, running, sure = look(between, points)
        offset = np.round(running - turns)
        print(f"\n{title}\n{HEAD}")
        for n, (name, *_) in enumerate(parts):
            share(name[:28], across[group == n], offset[group == n], group[group == n])
        share(whole, across, offset, group)
        moved, there, _ = look(between, elsewhere(points, group))
        share("  by chance", moved, np.round(there - turns), group)
        surest([(whole, sure, *judged(across, offset, group))])
        if len(numbered) > 1:
            print()
            chain(sorted(numbered, key=lambda p: p[0]), between, axis, sense)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll")
    parser.add_argument("out", type=Path, help="folder made by `sheetwalk make` and `sheetwalk unroll`")
    parser.add_argument("--people", action="store_true")
    parser.add_argument("--segments", action="store_true")
    parser.add_argument("--fit", action="store_true", help="downloads 0.9 GB")
    parser.add_argument("--z", nargs=2, type=int, metavar=("FROM", "TO"), help="only these heights")
    parser.add_argument("--also", nargs="+", default=[], metavar="NAME=FOLDER")
    args = parser.parse_args()
    axis, sense = Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    ours = Unrolled(args.out / FOLDER, axis, sense)
    z_range = heights(ours, args.fit, args.z)
    print(f"z {z_range[0]:.0f} to {z_range[1]:.0f}")
    judges = {"sheetwalk": ours} | ({"published fit": fitted(axis, sense)} if args.fit else {})
    judges |= {name: Unrolled(Path(place), axis, sense) for name, place in (a.split("=", 1) for a in args.also)}
    if args.people:
        judge_traced(judges, axis, sense, z_range)
    if args.segments:
        judge_segments(judges, Scroll.named(args.scroll), axis, sense, z_range)


if __name__ == "__main__":
    main()
