"""Ours beside ten windings of PHerc. 0139 that somebody else has corrected.

    python bench/corrected.py OUT [FOLDER]

37 windings of PHerc. 0139 are published, w023 to w059, and surfaces.py judges ours by them. But they are no clean
truth: layerslip (https://github.com/cwklurks/layerslip) finds that some change to a neighbouring sheet on the way, and
its author has published windings 40 to 49 with that undone. This judges ours by the 37 as they are, and once more
with these ten in their place. The criterion was fixed before the first run: of the points on which one of our windings
lies within 4 voxels, how many have the number of theirs, with one shift for all 37 together.

The ten lie in another scan of the scroll. They are moved to ours by the transform that the Vesuvius Challenge team has
published, and how well that fits is measured on the published windings, which exist in both.

The other way round: would ours have told where the published windings are wrong? They are called wrong where one of
ours lies on them and has another number. On the ten one can count how often the correction says the same. The places on
the others are written to a table (--table), the largest first, with rows and columns of the published mesh and a point
of it in voxels of its scan. A third witness are the patches of ATLAS-15k (--patches, see atlas.py), each traced on one
sheet: where ours and the published winding part ways within one of them, one of the two has left that sheet.

layerslip reads the same surface prediction as sheetwalk, so the two are not independent in everything.
"""

import argparse
import json
import re
from pathlib import Path

import atlas
import numpy as np
from scipy.ndimage import label, uniform_filter
from scipy.spatial import cKDTree
from segments import chained, majority
from surfaces import THICK, Surfaces, Unrolled, elsewhere, look, vertices
from traced import mesh, segments

from sheetwalk.inputs import facts
from sheetwalk.unroll import FOLDER
from sheetwalk.volumes import BUCKET, Axis, Scroll, read_file

NAME = "PHerc0139"
OTHER = "20250728140407"  # the scan in which the corrected windings lie
MOVE = f"{BUCKET}/{NAME}/transforms/20260102150214-to-{OTHER}-r2/fit/transform.json"
SET = "https://huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip/resolve/main/PHerc0139-w040-w049"
TEN = range(40, 50)  # what has been corrected
EVERY = 20.0  # voxels between two vertices that are looked at
WIDE, SMALL = 5, 0.5  # a place on another sheet: more than half of so many vertices around are; cm2 it has at least


def moved(points, matrix, voxel):
    """Points z y x of the other scan in ours."""
    turn, shift = matrix[:, :3], matrix[:, 3]
    return (((points[..., ::-1] - shift) @ np.linalg.inv(turn).T / voxel)[..., ::-1]).astype(np.float32)


def part(number, points, axis, sense):
    """Of one winding: its number, and points, way across the sheet, turns, and row and column in its mesh, taken as
    coarse for all of them."""
    steps = [np.nanmedian(np.linalg.norm(np.diff(points, axis=k), axis=-1)) for k in (0, 1)]
    by = [max(1, round(EVERY / step)) for step in steps]
    *found, good = vertices(points[:: by[0], :: by[1]], axis, sense)
    return number, *found, np.argwhere(good) * by


def beside(points, there, across):
    """How far points lie beside a surface, across the sheet."""
    away, i = cKDTree(there).query(points, distance_upper_bound=20, workers=-1)
    k = np.isfinite(away)
    return np.abs(((points[k] - there[i[k]]) * across[i[k]]).sum(-1))


def together(parts, axis, sense):
    """Of all windings: points, turns that go on from one to the next, numbers, and the surfaces between two heights."""
    ends = [np.percentile(p[3], (0.5, 99.5)) for p in parts]
    shifts = chained([(p[0], None, None, *end) for p, end in zip(parts, ends)])
    points, across = (np.concatenate([p[k] for p in parts]) for k in (1, 2))
    turns = np.concatenate([p[3] + shift for p, shift in zip(parts, shifts)])

    def between(lo, hi):
        k = (points[:, 0] >= lo) & (points[:, 0] < hi)
        return Surfaces(points[k], across[k], turns[k], axis, sense)

    return points, turns, np.repeat([p[0] for p in parts], [len(p[1]) for p in parts]), between


def judge(name, parts, ours, axis, sense):
    """parts: for every winding what `part` gives."""
    points, turns, number, theirs = together(parts, axis, sense)
    ten = np.isin(number, TEN)
    twice = look(theirs, points, skip=turns)[0] < THICK
    print(f"\n{name}: {len(points)} points, left out {twice.mean():.1%}, on which two of them run")
    for title, places in (("as they are", points), ("by chance", elsewhere(points, number))):
        away, running, _ = look(ours, places)
        asked = (away < THICK) & ~twice
        off = np.round(running - turns)
        off -= majority(off[asked])[0]
        of = lambda these: (
            f"{(off[asked & these] == 0).mean():.1%}, or one beside it {(abs(off[asked & these]) <= 1).mean():.1%}"
        )
        print(f"{title:12s} one of ours within 4 voxels {(away < THICK).mean():.1%}; the same number {of(True)}")
        print(f"{'':12s} on 40 to 49 {(away < THICK)[ten].mean():.1%}; the same number {of(ten)}")
        if title == "as they are":
            line = [f"w{n} {(off[asked & (number == n)] == 0).mean():.0%}" for n in np.unique(number)]
            print(f"{'':12s} each:", ", ".join(line))
            wrong = np.where(away < THICK, off, np.nan)
    return {n: wrong[number == n] for n in np.unique(number)}


def places(wrong, at, square):
    """Where a winding lies on another sheet: for each such place by how many sheets, and which of its points.

    wrong: by how many sheets each point is off, NaN where that is not known. at: its row and column among the points
    """
    known, found = np.zeros(at.max(0) + 1, np.float32), []
    known[tuple(at.T)] = np.isfinite(wrong)
    known = uniform_filter(known, WIDE)
    for sign in np.unique(wrong[np.abs(wrong) > 0]):
        here = np.zeros(known.shape, np.float32)
        here[tuple(at.T)] = wrong == sign
        pieces, count = label((uniform_filter(here, WIDE) > known / 2) & (known > 0.25))
        pieces = pieces[tuple(at.T)]
        found += [(int(sign), k) for k in (pieces == i for i in range(1, count + 1)) if k.sum() * square >= SMALL]
    return found


def proofread(wrong, published, corrected, names, scale, voxel, file):
    """Would ours have told what the correction has moved? And what do they tell about the other windings?"""
    square, said, done, held, rows, marks = (EVERY * voxel / 1e4) ** 2, [], [], [], [], []  # cm2 of one point
    for (n, points, _, _, place), (_, there, across, *_) in zip(published, corrected):
        step = [np.gcd.reduce(np.diff(np.unique(k))) for k in place.T]
        found = places(wrong[n], place // step, square)
        marks.append(np.any([k for _, k in found], axis=0) if found else np.zeros(len(points), bool))
        if n in TEN:
            away, i = cKDTree(there).query(points, workers=-1)
            aside = np.abs(((points - there[i]) * across[i]).sum(-1))
            done.append((aside > THICK) | (away > 2 * EVERY))
            said.append(wrong[n])
            held += [(k.sum() * square, done[-1][k].mean()) for _, k in found]
            continue
        for sign, k in found:
            (top, left), (bottom, right) = place[k].min(0), place[k].max(0)
            middle = points[k][np.linalg.norm(points[k] - points[k].mean(0), axis=1).argmin()]
            middle = (middle * scale).round().astype(int)
            rows.append((names[n], n, n + sign, round(k.sum() * square, 1), top, bottom, left, right, *middle))
    said, done, (size, share) = np.concatenate(said), np.concatenate(done), np.array(held).T
    known, off = np.isfinite(said), np.abs(said) > 0
    print(f"\nthe correction has moved {done.mean():.1%} of the ten windings, {len(done) * square:.0f} cm2 in all")
    print(
        f"of what it moved, ours lies on {known[done].mean():.1%} and calls {off[done & known].mean():.1%} of that wrong"
    )
    print(f"of what it left, ours calls {off[~done & known].mean():.1%} wrong", end="; ")
    print(f"of all that ours calls wrong it has moved {done[off].mean():.1%}")
    print(f"places of {SMALL} cm2 and more that ours calls wrong: {len(size)}, {size.sum():.0f} cm2 together;", end=" ")
    print(f"it has moved {(size * share).sum() / size.sum():.1%} of them, more than half of {(share > 0.5).sum()}")
    rows.sort(key=lambda row: -row[3])
    print(
        f"on the other {len(published) - len(TEN)}: {len(rows)} such places, {sum(row[3] for row in rows):.0f} cm2 together"
    )
    if file:
        head = "published_as,winding,on_the_sheet_of,cm2,first_row,last_row,first_column,last_column,z,y,x"
        file.write_text("\n".join([head, *(",".join(map(str, row)) for row in rows)]) + "\n")
    return np.concatenate(marks)


def witness(published, marks, ours, axis, sense):
    """Where ours and a published winding part ways within one patch of ATLAS-15k, which of them stays on one winding?

    marks: which of the published points lie in a place that ours calls wrong
    """
    found = list(atlas.patches(NAME))
    nodes, patch = atlas.into_ours(NAME, np.concatenate(found)), np.repeat(np.arange(len(found)), [*map(len, found)])
    points, _, number, theirs = together(published, axis, sense)
    k = (nodes[:, 0] >= points[:, 0].min()) & (nodes[:, 0] <= points[:, 0].max())
    nodes, patch = nodes[k], patch[k]
    (one, a, _), (other, b, _) = look(theirs, nodes), look(ours, nodes)
    on = (one < THICK) & (other < THICK)
    nodes, patch, a, b = nodes[on], patch[on], a[on], b[on]
    point, votes = cKDTree(points).query(nodes, workers=-1)[1], {}
    for n in np.unique(patch):
        k = patch == n
        apart = np.sort(np.unique(np.round(b[k] - a[k]), return_counts=True)[1])
        if k.sum() < 20 or len(apart) < 2 or apart[-2] < 0.15 * k.sum():
            continue
        steady = [(np.abs(turns[k] - np.median(turns[k])) < 0.5).mean() for turns in (a, b)]
        inside, ten = marks[point[k]].mean() > 0.1, np.isin(number[point[k]], TEN).mean() > 0.5
        where = ("in" if inside else "outside") + " these places on " + ("40 to 49" if ten else "the others")
        votes.setdefault(where, []).append(np.sign(round(steady[1] - steady[0], 1)))
    print(f"\npatches of ATLAS-15k on which both lie: {len(np.unique(patch))}; where they part ways in one of them,")
    for where, vote in sorted(votes.items()):
        ours_, theirs_ = vote.count(1), vote.count(-1)
        print(f"{where}: {len(vote)}, ours stays on one winding in {ours_}, the published one in {theirs_}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder with our windings and count")
    parser.add_argument("set", nargs="?", default=SET, help="the ten corrected windings, on disk or public")
    parser.add_argument("--table", type=Path, help="where ours calls the others wrong, as csv")
    parser.add_argument("--patches", action="store_true", help="ask ATLAS-15k too (needs `pip install pyarrow`)")
    args = parser.parse_args()
    axis, sense = Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    ours = Unrolled(args.out / FOLDER, axis, sense)
    matrix = np.array(json.loads(read_file(MOVE))["transformation_matrix"], float)[:3]

    published, corrected, far, names = [], [], [], {}
    for folder, url, scale in segments(Scroll.named(NAME)):
        if not (number := re.match(r"\d+-w(\d+)_", folder)):
            continue
        number, points = int(number[1]), mesh(url, scale)
        names[number] = folder
        published.append(part(number, points, axis, sense))
        if number in TEN:
            there = moved(mesh(re.sub(r"-on-.*", f"-on-{OTHER}-9.362um.tifxyz", url)), matrix, scale)
            far.append(beside(there[np.isfinite(there).all(-1)], *vertices(points, axis, sense)[:2]))
            points = moved(mesh(f"{args.set}/{folder}_layerslip"), matrix, scale)
        corrected.append(part(number, points, axis, sense))
    far = np.concatenate(far)
    print(
        f"moved to our scan the published windings 40 to 49 lie {np.median(far):.2f} voxels beside themselves, ", end=""
    )
    print(f"95 % of the points at most {np.quantile(far, 0.95):.2f}")
    for parts in (published, corrected):
        for i, p in enumerate(parts):
            inside = (p[1][:, 0] >= ours.z_range[0]) & (p[1][:, 0] < ours.z_range[1])
            parts[i] = p[0], *(values[inside] for values in p[1:])
        parts.sort(key=lambda p: p[0])
    wrong = judge("the 37 as published", published, ours, axis, sense)
    judge("with the ten corrected", corrected, ours, axis, sense)
    marks = proofread(wrong, published, corrected, names, scale, facts(args.out)["voxel_size_um"], args.table)
    if args.patches:
        witness(published, marks, ours, axis, sense)


if __name__ == "__main__":
    main()
