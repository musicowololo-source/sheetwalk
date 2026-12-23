"""Compare a store with rows of sheets that people have counted.

The annotators of PHerc. Paris 4 went across the scroll in short lines and gave every sheet
they crossed the next number. This script looks up the numbers of the same sheets in a store
made by sheetwalk and compares them with two results of the Vesuvius Challenge team:

--fit        the published spiral fit ("generation 19"), which had these very rows among its inputs
--inference  the store of their winding model. Its rays have no number of their own, so this
             comparison is about pairs of counted sheets that one ray crosses: is the difference
             that the ray gives, the only thing the spiral fit reads, the one people counted?

The annotators also clicked along single sheets. All points of such a strip have to come out with the
same number. The published fit does not name these strips among its inputs. And they gave a few
points an absolute number, counted from the axis: with one shift for the whole scroll, because the
first number is a matter of choice, all of them have to come out right. The fit had these, too.

All results are judged by the same points, those for which every one of them has a number.

Every two sheets of a row are a relative winding annotation too. The recounts of sheetwalk tell
which of ours to trust: it also prints how many of all pairs are right, and how many of those that
every recount agrees on.

sheetwalk itself never reads the rows.

    sheetwalk make PHercParis4 PHercParis4
    python bench/rows.py PHercParis4/winding_inference --fit --inference
"""

import argparse
from functools import cache, reduce
from io import BytesIO
from itertools import combinations

import numpy as np
import tifffile
from scipy.spatial import cKDTree
from traced import SPIRAL, absolute_points, clicked_strips, counted_rows

from sheetwalk import store
from sheetwalk.volumes import BUCKET, Scroll, read_file

FIT = f"{BUCKET}/PHercParis4/segments/20260926044226-spiral-output-generation-19/mesh"
REACH = 45.0  # a sheet is recognised by what was found on it within this many voxels of the point
THICK = 4.0  # and at most so far above or below the point
ZONES = (0, 40, 65, 80, 100, 135)  # windings, from the axis outward
LENGTHS = ((1, 9), (10, 29), (30, 99))  # windings that a row crosses
TUNED = (8448, 11520)  # slices on which the weights of sheetwalk were chosen
APART = ((1, 1), (2, 4), (5, 15))  # windings between two sheets, in the comparison of single rays
UNKNOWN = np.iinfo(np.int16).min


def turn(points, axis):
    """Direction seen from the axis as a part of one turn. A winding begins where it is 0."""
    y, x = (points[..., 1:] - axis(points[..., 0])).T
    return np.arctan2(y, x).T / (2 * np.pi) % 1


def close(count, place, asked, part=2_000_000):
    """Which of so many points lie near one of those asked about. A whole scroll has 26 million.

    place: gives the points z y x of an array of indices
    """
    near = cKDTree(asked)
    parts = [np.arange(k, min(k + part, count)) for k in range(0, count, part)]
    found = [k[np.isfinite(near.query(place(k), distance_upper_bound=REACH + 1)[0])] for k in parts]
    return np.concatenate([np.zeros(0, int), *found])


class Sheets:
    """Points on numbered sheets, each with the direction across the sheet."""

    def __init__(self, points, across, winding, axis):
        self.points, self.across, self.winding, self.axis = points, across, winding, axis
        self.tree = cKDTree(points)

    def near(self, point):
        """Points around the given one, nearest first, and how far across the sheet they are off."""
        i = np.array(self.tree.query_ball_point(point, REACH), int)
        i = i[np.argsort(np.linalg.norm(self.points[i] - point, axis=1))]
        return i, np.abs(((self.points[i] - point) * self.across[i]).sum(1))

    def carried(self, i, point):
        """Windings of points i, carried round the axis to the point's side of the cut."""
        return self.winding[i] + np.round(turn(self.points[i], self.axis) - turn(point[None], self.axis)).astype(int)


class Store(Sheets):
    """The crossings of a store around the points it is going to be asked about."""

    def __init__(self, root, axis, asked):
        rays = store.read(root)
        ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
        place = lambda k: rays["origin"][ray[k]] + rays["t"][k, None] * rays["step"][ray[k]]
        k = close(len(ray), place, asked)
        self.ray, self.level, step = ray[k], rays["level"][k].astype(int), rays["step"][ray[k]]
        winding = rays["winding"][k].astype(int) if "winding" in rays else np.full(len(k), UNKNOWN)
        super().__init__(place(k), step / np.linalg.norm(step, axis=1, keepdims=True), winding, axis)
        self.recounts = rays["recounts"][k] if "recounts" in rays else np.zeros((len(k), 0), np.int8)

    def on_sheet(self, point):
        """The crossings on the sheet through the point that have the number most of them have, and it."""
        i, off = self.near(point)
        i = i[(off < THICK) & (self.winding[i] != UNKNOWN)]
        carried = self.carried(i, point)
        values, votes = np.unique(carried, return_counts=True)
        if not len(values) or 2 * votes.max() <= votes.sum():
            return i[:0], np.nan
        return i[carried == values[votes.argmax()]], values[votes.argmax()]

    def number(self, point):
        """The number most crossings on the sheet through the point have."""
        return self.on_sheet(point)[1]

    def moved(self, point):
        """How far most crossings on that sheet are moved by each recount."""
        lines, votes = np.unique(self.recounts[self.on_sheet(point)[0]], axis=0, return_counts=True)
        return lines[votes.argmax()]

    def pairs(self, points):
        """For every two of the points whose sheets a ray crosses: the windings between them by each such ray."""
        met, said = {}, {}
        for a, point in enumerate(points):
            i, off = self.near(point)
            for q in i[off < THICK]:
                met.setdefault(self.ray[q], {}).setdefault(a, self.level[q])
        for level in met.values():
            for a, b in combinations(sorted(level), 2):
                said.setdefault((a, b), []).append(abs(level[b] - level[a]))
        return said


@cache
def fit_images():
    """The mesh of the published fit, x, y and z of its vertices, and the winding of most of them."""
    images = [f"intermediate/tifxyz_normalized/{n}.tif" for n in "xyz"] + ["spiral-fit/windings.tif"]
    return [tifffile.imread(BytesIO(read_file(f"{FIT}/{image}"))) for image in images]


class Fit(Sheets):
    """The published fit between two heights, if need be only around the points it is going to be asked about."""

    def __init__(self, axis, z_range, asked=None):
        x, y, z, label = fit_images()
        rows = np.flatnonzero(((z > z_range[0] - 100) & (z < z_range[1] + 100)).any(1))
        part = slice(rows[0], rows[-1] + 1)
        points = np.stack([z[part], y[part], x[part]], -1).astype(np.float32)
        winding = np.array([self.follow(p, q, axis) for p, q in zip(points, label[part])])
        self.mesh = points, winding  # rows are lines along the sheet, 0 where there is none
        good = np.flatnonzero(winding > 0)
        if asked is not None:
            good = good[close(len(good), lambda k: points.reshape(-1, 3)[good[k]], asked)]
        i, j = np.divmod(good, points.shape[1])
        step = lambda di, dj: points[np.clip(i + di, 0, len(points) - 1), np.clip(j + dj, 0, points.shape[1] - 1)]
        across = np.cross(step(1, 0) - step(-1, 0), step(0, 1) - step(0, -1))
        across /= np.linalg.norm(across, axis=-1, keepdims=True) + 1e-9
        super().__init__(points[i, j], across, winding[i, j], axis)

    @staticmethod
    def follow(points, label, axis):
        """Winding of every vertex in one row of the mesh, a line along the sheet.

        The label image leaves out the places near the cut where two meshes were joined, so the
        winding is counted along the row and only its start is taken from the labels.
        """
        out = np.zeros(len(points), int)
        valid = np.flatnonzero((points > 0).all(-1))
        if len(valid):
            passed = -np.append(0, np.cumsum(np.round(np.diff(turn(points[valid], axis))))).astype(int)
            run = np.append(0, np.cumsum(np.diff(valid) > 5))  # a hole in the mesh begins a new count
            for part in np.split(np.arange(len(valid)), np.flatnonzero(np.diff(run)) + 1):
                known = label[valid[part]] > 0
                if known.any():
                    out[valid[part]] = passed[part] + np.median((label[valid[part]] - passed[part])[known])
        return out

    def number(self, point):
        """The number of the fitted sheet nearest to the point."""
        i, off = self.near(point)
        return self.carried(i[off.argmin()][None], point)[0] if len(i) else np.nan


def count(sheets, points):
    """Numbers along a row as if the cut between windings did not cross it, and where there are any."""
    number = np.array([sheets.number(p) for p in points], float)
    number[1:] += np.cumsum(np.round(np.diff(turn(points, sheets.axis))))
    return np.flatnonzero(np.isfinite(number)), number


def counts(judged, points):
    """The points that all of them have a number for, and the numbers each has along the row."""
    answers = [count(sheets, points) for _, sheets in judged]
    found = reduce(np.intersect1d, [found for found, _ in answers])
    return found, [number for _, number in answers]


def judge_strips(judged, strips):
    """Print how many points along single sheets have the number that most of their strip has."""
    total, common = np.zeros((len(judged), 3), int), 0
    for strip in strips:
        found, numbers = counts(judged, strip)
        common += len(found)
        for line, number in zip(total, numbers):
            most = np.unique(number[found], return_counts=True)[1].max(initial=0)
            line += most, most == len(found) > 0, np.isfinite(number).sum()
    print(
        f"{sum(map(len, strips))} points clicked along {len(strips)} sheets, {common} of them have a number everywhere"
    )
    for (title, _), (right, whole, known) in zip(judged, total):
        print(
            f"{title}: {right / max(common, 1):.1%} of those have the number of most points on their sheet, "
            f"{whole} sheets have one number from end to end; {known} points have a number"
        )


def judge_absolute(judged, points, human):
    """Print how many numbered points come out right with one shift for all of them."""
    shifts = np.array([[sheets.number(p) for p in points] for _, sheets in judged], float) - human
    common = np.isfinite(shifts).all(0)
    for (title, _), shift in zip(judged, shifts):
        if common.any():
            right = np.unique(shift[common], return_counts=True)[1].max()
            print(f"{title}: {right} of {common.sum()} points numbered from the axis are right, of {len(points)}")


def agreed_pairs(store, rows):
    """Print how many pairs of sheets in one row are right, and how many of those that all recounts agree on."""
    found = []
    for _, points, human in rows:
        known, number = count(store, points)
        if len(known) < 2:
            continue
        moved = np.stack([store.moved(points[k]) for k in known])
        a, b = np.triu_indices(len(known), 1)
        apart = np.abs(human[known[b]] - human[known[a]])
        right = number[known[b]] - number[known[a]] == apart
        found.append(np.stack([apart, right, (moved[a] == moved[b]).all(1), np.full(len(a), 1 / len(a))], 1))
    apart, right, agreed, weight = np.concatenate(found).T
    print("\npairs of sheets in one row, every row weighs the same: right | right where all recounts agree")
    for lo, hi in (*APART, (16, 99), (1, 99)):
        k = (apart >= lo) & (apart <= hi)
        both = k & (agreed > 0)
        if both.any():
            print(
                f"  {lo:2d} to {hi:2d} apart: {np.average(right[k], weights=weight[k]):6.1%} | "
                f"{np.average(right[both], weights=weight[both]):6.1%} of the {weight[both].sum() / weight[k].sum():.0%}"
            )


def on_rays(sheets, rows, middle):
    """Sum of the shares of rays that are right, and number of pairs, by zone and distance."""
    table = np.zeros((len(ZONES) - 1, len(APART), 2))
    for (_, points, human), winding in zip(rows, middle):
        zone = np.searchsorted(ZONES, winding, "right") - 1
        if not 0 <= zone < len(table):
            continue
        for (a, b), said in sheets.pairs(points).items():
            apart = abs(human[b] - human[a])
            for c, (lo, hi) in enumerate(APART):
                if lo <= apart <= hi:
                    table[zone, c] += np.mean(np.array(said) == apart), 1
    return [[(right, int(n)) for right, n in line] for line in table]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store")
    parser.add_argument("--fit", action="store_true", help="judge the published fit too (downloads 0.9 GB)")
    parser.add_argument("--inference", action="store_true", help="compare rays with the published store (0.2 GB)")
    args = parser.parse_args()
    axis, (low, high, _) = Scroll.named("PHercParis4").axis, store.extent(args.store)
    z_range = low[0], high[0]
    rows, strips = list(counted_rows(axis, z_range)), list(clicked_strips(z_range))
    absolute = absolute_points(z_range)
    asked = np.concatenate([p for _, p, _ in rows] + strips + [absolute[0]])
    mine = Store(args.store, axis, asked)
    judged = [("sheetwalk", mine)] + ([("published fit", Fit(axis, z_range, asked))] if args.fit else [])
    print(f"{len(rows)} rows, {sum(len(p) for _, p, _ in rows)} points")
    print("row          z  winding  people  " + "  ".join(name for name, _ in judged))
    result = []
    for name, points, human in rows:
        found, numbers = counts(judged, points)  # all are judged by the same points
        a, b = found[[0, -1]] if len(found) > 1 else (0, 0)
        line, text = [], ""
        for (title, _), number in zip(judged, numbers):
            if a == b:
                line.append((np.nan, np.nan, np.nan))
                text += "-".rjust(len(title) + 2)
                continue
            line.append((np.median(number[found]), abs(human[b] - human[a]), number[b] - number[a]))
            text += f"{line[-1][2]:.0f} of {line[-1][1]:.0f}".rjust(len(title) + 2)
        result.append(line)
        print(f"{name:8s} {points[0, 0]:6.0f} {line[0][0]:8.0f} {np.ptp(human):7.0f}{text}")
    result, height = np.array(result), np.array([points[:, 0].mean() for _, points, _ in rows])
    print()
    for i, (title, _) in enumerate(judged):
        winding, human, here = result[:, i].T
        error = np.abs(here - human)
        known = np.isfinite(error)
        print(
            f"{title}: {(error == 0).sum()} of {known.sum()} rows exact, {(error == 1).sum()} off by one, {(error > 1).sum()} by more"
        )
        for lo, hi in zip(ZONES, ZONES[1:]):
            here_ = known & (result[:, 0, 0] >= lo) & (result[:, 0, 0] < hi)
            if here_.any():
                total = human[here_].sum()
                print(
                    f"  windings {lo:3d}-{hi:3d}: {(error[here_] == 0).sum():3d} of {here_.sum():3d} exact, "
                    f"{here[here_].sum():.0f} windings where people counted {total:.0f}"
                )
        for lo, hi in LENGTHS:
            here_ = known & (human >= lo) & (human <= hi)
            print(f"  rows over {lo} to {hi} windings: {(error[here_] == 0).sum()} of {here_.sum()} exact")
        tuned = (height >= TUNED[0]) & (height < TUNED[1])
        for where, here_ in ((f"slices {TUNED[0]} to {TUNED[1]}", known & tuned), ("other slices", known & ~tuned)):
            print(f"  {where}: {(error[here_] == 0).sum()} of {here_.sum()} exact")
    if len(judged) == 2:
        wrong = result[..., 1] != result[..., 2]
        print(
            f"wrong in both: {wrong.all(1).sum()}, in sheetwalk only: {(wrong[:, 0] & ~wrong[:, 1]).sum()}, "
            f"in the fit only: {(wrong[:, 1] & ~wrong[:, 0]).sum()}"
        )
    print()
    judge_strips(judged, strips)
    judge_absolute(judged, *absolute)
    if mine.recounts.shape[1]:
        agreed_pairs(mine, rows)
    if args.inference:
        theirs = Store(f"{SPIRAL}/winding_inference", axis, asked)
        print("\npairs of counted sheets on one ray, share of right differences (number of pairs)")
        print(
            "windings                    "
            + "".join(f"{a}-{b} apart".rjust(16) if b > a else "next".rjust(16) for a, b in APART)
        )
        tables = [
            (title, on_rays(sheets, rows, result[:, 0, 0]))
            for title, sheets in (("sheetwalk", mine), ("winding model", theirs))
        ]
        for z, (lo, hi) in enumerate(zip(ZONES, ZONES[1:])):
            for title, table in tables:
                print(
                    f"{lo:3d}-{hi:3d}  {title:18s} "
                    + "".join(f"{100 * r / n:7.1f}% ({n:4d})" if n else " " * 15 for r, n in table[z])
                )


if __name__ == "__main__":
    main()
