"""Judge the certificate of `sheetwalk certify` by what people counted and traced.

    python bench/certify.py rows PHercParis4 OUT [--rays STORE]
    python bench/certify.py fibres PHerc0332 OUT FIBRES

OUT is the folder made by `sheetwalk make` and `unroll`, or unpacked from the release.

rows    The annotators of PHerc. Paris 4 went across the scroll in short lines and gave every sheet they crossed the
        next number. Every two points of a row that fit into a cube of 224 voxels are a pair: people say how many
        windings lie between them. Beside our number stands the team's winding inference model, by the rays of its
        published store that pass both points. They are read at the points themselves, without our surfaces.
fibres  FIBRES holds fibres that the team traced by hand, the files of
        https://huggingface.co/buckets/scrollprize/datasets/tree/spiral, <scroll>/fibers, as JSON or as the small
        npz that keeps `line` and `tag` of each. A fibre runs on one sheet, so one turn on it lies on the next
        winding: a pair is a place on a fibre and the place one turn on, every 1/24 turn. Only the main line of
        fibres that run around the scroll (tag H) for more than one turn is taken.

Judged are the pairs of which both places have one of our windings on their sheet, within 4 voxels. Our number is the
difference of the running numbers of the two windings. It is certified if every step from winding to winding between
the two places is certified, each in the block of the point nearest to the straight line between them. Where both
places lie on one and the same winding of ours there is no step, and the certificate has nothing to say. So all is
printed twice: for all judged pairs, and for those between which we count one winding or more, which is the fair
question to the certificate. The certificate is worked out here by the code of the command, around the pairs only, so
OUT needs nothing but windings.

By chance: every second place is moved by 10 to 60 voxels in a random direction across the scroll, and all is asked
again. Ranges: rows or fibres are drawn again 2,000 times, and 95 % of what comes out lies in the range. Three simpler
second opinions are tried at the share of pairs that the certificate keeps: our confidence, the distance between the
sheets, and one line where the certificate asks a block of them. sheetwalk reads none of these rows and fibres.
"""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import tifffile
from rows import TUNED, ZONES
from scipy.spatial import cKDTree
from surfaces import THICK, Surfaces, elsewhere
from traced import SPIRAL, counted_rows

from sheetwalk import certify, store, volumes
from sheetwalk.inputs import facts
from sheetwalk.numbering import angles

CUBE = 204  # voxels by which the two points of a pair differ at most in every direction: they fit a cube of 224
EVERY = 1 / 24  # turns from one place on a fibre to the next
FINER = 4  # voxels of the scan the fibres were traced on per voxel here
WIDE = 110.0  # voxels around the pairs within which the lines of the certificate are drawn: all of every block asked
ALONG = 16.0  # voxels from the straight line between two places within which the point of a winding is looked for
MOST = 40  # windings between two places beyond which nothing is certified
CLOSE, ALSO, AT = 12.0, 20.0, 8.0  # voxels within which a ray passes a point, and from the point to its crossing
DRAWS = 2000
NOT_ASKED = 254
SPACINGS, APART, SURE = (0, 12, 15, 18, 24, 999), (1, 2, 4, 7, 999), (0, 50, 80, 95, 101)


def row_pairs(axis):
    """Inner and outer place, windings between them by people, and number of the row, for all pairs of all rows."""
    out = []
    for row, (_, points, human) in enumerate(counted_rows(axis, (0, np.inf))):
        i, j = np.triu_indices(len(points), 1)  # the points run outward
        k = (np.abs(points[i] - points[j]) < CUBE).all(1) & (human[i] != human[j])
        out.append((points[i[k]], points[j[k]], np.abs(human[j[k]] - human[i[k]]), np.full(k.sum(), row)))
    return [np.concatenate(part) for part in zip(*out)]


def fibre_pairs(folder, axis, sense):
    """A place, the place one turn on, the one winding between them, and number of the fibre, for all fibres."""
    out = []
    for fibre, file in enumerate(sorted([*folder.glob("*.npz"), *folder.glob("*.json")])):
        if file.suffix == ".npz":
            with np.load(file) as kept:
                line, tag = kept["line"].astype(float), str(kept["tag"])
        else:
            try:
                read = json.loads(file.read_text())
            except ValueError:  # a download that was cut off
                print(f"{file.name} cannot be read and is left out")
                continue
            line = np.array(read.get("line_points") or np.zeros((0, 3)), float).reshape(-1, 3)
            tag = (read.get("hv_classification") or {}).get("automatic_tag")
        if tag != "H" or len(line) < 5:
            continue
        line = (line[:, ::-1] + 0.5) / FINER - 0.5
        length = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        points = np.stack([np.interp(np.arange(0, length[-1], 2.0), length, c) for c in line.T], 1)
        turn = np.unwrap(angles(points, axis, sense)) / (2 * np.pi)
        if len(points) < 20 or np.ptp(turn) <= 1:
            continue
        order = np.argsort(turn)
        begin = np.arange(turn.min(), turn.max() - 1, EVERY)
        a, b = (order[np.searchsorted(turn[order], begin + n).clip(max=len(turn) - 1)] for n in (0, 1))
        k = (np.abs(turn[a] - begin) < 0.02) & (np.abs(turn[b] - begin - 1) < 0.02)
        out.append((points[a[k]], points[b[k]], np.ones(k.sum()), np.full(k.sum(), fibre)))
    return [np.concatenate(part) for part in zip(*out)]


def asked(windings, surface, places):
    """What the line from every point of a winding near these places says, as one grid for every winding."""
    near, layers = cKDTree(places), certify.Layers(surface)
    wanted = lambda points: np.isfinite(near.query(points, distance_upper_bound=WIDE, workers=-1)[0])
    answers = {n: np.full(windings.shape(n), NOT_ASKED, np.uint8) for n in windings.images}
    parts = np.floor((places[:, :1] + 0.5 + WIDE * np.linspace(-1, 1, 5)) / certify.PART)
    for part in np.unique(parts).astype(int):
        number, place, answer = certify.said(windings, layers, part, (-np.inf, np.inf), wanted)
        for n in np.unique(number):
            answers[n].reshape(-1)[place[number == n]] = answer[number == n]
    return answers, layers.surface.bytes


def certificates(answers, rule):
    """The certificate of every winding from what its lines say, as the command works it out, by one of the two rules."""
    out = {}
    for n, answer in answers.items():
        place = np.flatnonzero(answer.reshape(-1) != NOT_ASKED)
        said = answer.reshape(-1)[place]
        said = np.where(said == certify.UNKNOWN, said, (said & rule > 0) * certify.ONE).astype(np.uint8)
        counts = certify.blocks(answer.shape, place, said)[1]
        out[n] = certify.percent(counts).reshape([-(-s // certify.BLOCK) for s in answer.shape])
    return out


def numbered(windings, sure, first, second):
    """For pairs of places: whether both lie on a winding, our number of windings between them, the lower confidence
    of the two, winding and place in its grid of the point from which every step between them begins, and the winding
    at the first place."""
    both = np.concatenate([first, second])
    found = []
    for n in windings.images:
        here = windings.between(n, both[:, 0].min() - 40, both[:, 0].max() + 40)
        if here is None:
            continue
        place, points, across, turn = here
        k = ((points[:, 1:] > both[:, 1:].min(0) - 60) & (points[:, 1:] < both[:, 1:].max(0) + 60)).all(1)
        if k.any():
            level = sure[n].reshape(-1)[place[k]]
            found.append((points[k], across[k], n + turn[k], np.full(k.sum(), n), place[k], level))
    steps = [None] * len(first)
    if not found:
        return np.zeros(len(first), bool), np.zeros(len(first)), np.zeros(len(first)), steps, np.zeros(len(first))
    points, across, running, winding, place, level = (np.concatenate(part) for part in zip(*found))
    s = Surfaces(points, across, running, windings.axis, windings.sense, level)
    (off_a, run_a, v_a), (off_b, run_b, v_b) = s.nearest(first), s.nearest(second)
    on, aside = (off_a < THICK) & (off_b < THICK), s.turn(second) - s.turn(first)
    apart = np.round(run_b - run_a - (aside - np.round(aside)))
    for q in np.flatnonzero(on & (apart >= 1) & (apart <= MOST)):
        way = second[q] - first[q]
        length = np.linalg.norm(way)
        samples = first[q] + np.linspace(0, 1, int(length / 6) + 2)[:, None] * way
        v = np.unique(np.concatenate(s.tree.query_ball_point(samples, ALONG)).astype(int))
        share = np.clip((points[v] - first[q]) @ way / max(length**2, 1e-9), 0, 1)
        away = np.linalg.norm(points[v] - first[q] - share[:, None] * way, axis=1)
        aside = s.turn(first[[q]]) - s.turn(points[v])
        step = np.round(running[v] + aside - np.round(aside) - run_a[q]).astype(int)
        order = np.lexsort((away, step))
        v, step = v[order], step[order]
        v, step = (a[np.append(True, np.diff(step) > 0)] for a in (v, step))  # of every winding the nearest point
        k = (step >= 0) & (step < apart[q])
        if k.sum() == apart[q]:
            steps[q] = winding[v[k]], place[v[k]]
    return on, apart, np.minimum(level[v_a], level[v_b]), steps, winding[v_a]


def every_step(steps, good):
    """Which pairs have all their steps good. good: tells it for windings and places in their grids."""
    return np.array([s is not None and all(good(n, p) for n, p in zip(*s)) for s in steps])


def judge(windings, sure, grids, first, second, group):
    """All there is to know about every pair: on a winding, our number, confidence, and certified in four ways."""
    answers, values, plain = grids
    columns = {n: windings.shape(n)[1] for n in windings.images}

    def value(grid):
        def good(n, p):
            v = grid[n][p // columns[n] // certify.BLOCK, p % columns[n] // certify.BLOCK]
            return certify.CERTIFIED <= v <= 100

        return good

    def one(n, p):
        return answers[n].reshape(-1)[p] not in (NOT_ASKED, certify.UNKNOWN) and answers[n].reshape(-1)[p] & certify.ONE

    out = {k: [] for k in ("on", "apart", "sure", "winding", "certified", "plain", "line", "steps")}
    for g in np.unique(group):
        on, apart, level, steps, winding = numbered(windings, sure, first[group == g], second[group == g])
        ways = (every_step(steps, good) for good in (value(values), value(plain), one))
        used = np.concatenate([np.zeros((2, 0), int), *[np.stack(s) for s in steps if s is not None]], 1)
        for key, part in zip(out, (on, apart, level, winding, *ways, used)):
            out[key].append(part)
    return {key: np.concatenate(part, -1) for key, part in out.items()}


class Rays:
    """The rays of a winding inference store, to be asked how many windings lie between two places."""

    def __init__(self, root):
        rays = store.read(root)
        scale = np.linalg.norm(rays["step"], axis=1)
        self.origin, self.way = rays["origin"].astype(float), rays["step"] / scale[:, None]
        self.offsets, self.level = rays["offsets"], rays["level"].astype(int)
        self.at = rays["t"] * np.repeat(scale, np.diff(self.offsets))  # voxels from the origin to every crossing
        self.reach = float(self.at.max())
        self.tree = cKDTree(self.origin + self.way * self.reach / 2)

    def between(self, first, second, close):
        """For every pair the windings between its places by each ray that passes both, read at the places."""
        both, said = np.concatenate([first, second]), [[] for _ in first]
        centre = both.mean(0)
        radius = np.linalg.norm(both - centre, axis=1).max() + self.reach / 2 + close
        near = np.array(self.tree.query_ball_point(centre, radius), int)
        if not len(near):
            return said
        o, u = self.origin[near, None], self.way[near, None]
        along = [((p - o) * u).sum(-1) for p in (first, second)]
        off = [np.linalg.norm(p - o - t[..., None] * u, axis=-1) for p, t in zip((first, second), along)]
        for r, q in zip(*np.nonzero((off[0] < close) & (off[1] < close))):
            at = self.at[self.offsets[near[r]] : self.offsets[near[r] + 1]]
            if len(at):
                x, y = (np.abs(at - t[r, q]).argmin() for t in along)
                if abs(at[x] - along[0][r, q]) <= AT and abs(at[y] - along[1][r, q]) <= AT:
                    level = self.level[self.offsets[near[r]] :]
                    said[q].append(abs(level[y] - level[x]))
        return said


def answer(said):
    """The most frequent answer of the rays of a pair, the share of the rays that give it, and their number."""
    if not said:
        return -1, 0.0, 0
    values, votes = np.unique(said, return_counts=True)
    most = values[votes == votes.max()]
    return most[np.abs(most - np.median(said)).argmin()], votes.max() / len(said), len(said)


class Shares:
    """Prints shares of pairs with their ranges: the rows or fibres are drawn again, the same ones for every line."""

    def __init__(self, group):
        self.member = np.unique(group, return_inverse=True)[1]
        count = self.member.max(initial=-1) + 1
        self.drawn = np.random.default_rng(0).integers(0, count, (DRAWS, count))

    def draws(self, part, whole):
        sums = [
            np.bincount(self.member, k.astype(float), minlength=self.drawn.max(initial=0) + 1) for k in (part, whole)
        ]
        with np.errstate(invalid="ignore", divide="ignore"):
            return sums[0][self.drawn].sum(1) / sums[1][self.drawn].sum(1)

    def text(self, part, whole):
        """Share of `part` in `whole`, both given as flags of the pairs, with its range and the number of pairs."""
        if not whole.sum():
            return "      -"
        low, high = np.nanpercentile(100 * self.draws(part & whole, whole), (2.5, 97.5))
        return f"{100 * (part & whole).sum() / whole.sum():5.1f} % ({low:4.1f} to {high:4.1f}) of {whole.sum():5d}"

    def more(self, part, whole, other, others):
        """By how many points the first share is higher than the second, with the range of the difference."""
        d = 100 * (self.draws(part & whole, whole) - self.draws(other & others, others))
        mean = 100 * ((part & whole).sum() / max(whole.sum(), 1) - (other & others).sum() / max(others.sum(), 1))
        return f"{mean:+5.1f} points ({np.nanpercentile(d, 2.5):+.1f} to {np.nanpercentile(d, 97.5):+.1f})"


def surest(score, among, count):
    """Flags of the `count` pairs with the highest score among those flagged."""
    k = np.flatnonzero(among)
    out = np.zeros(len(among), bool)
    out[k[np.argsort(-score[k], kind="stable")[:count]]] = True
    return out


def report(found, moved, human, group, far, first, shares):
    """Print the tables of one judgement. Returns the flags they are made of."""
    on, right = found["on"], found["on"] & (found["apart"] == human)
    kept, some = on & found["certified"], on & (found["apart"] >= 1)
    there, hit, sealed = moved["on"], moved["on"] & (moved["apart"] == human), moved["on"] & moved["certified"]
    print(
        f"{len(on)} pairs in {len(np.unique(group))} rows or fibres; both places on a winding: {shares.text(on, on | True)}"
    )
    print(f"  the same by chance, with the second place moved by 10 to 60 voxels: {shares.text(there, there | True)}")
    for title, among, by_chance in (
        ("all of these", on, there),
        ("those of them between which we count one winding or more", some, there & (moved["apart"] >= 1)),
    ):
        print(title)
        print(f"  our number right            {shares.text(right, among)}")
        print(f"  certified (share kept)      {shares.text(kept, among)}")
        print(f"  right among the certified   {shares.text(right, kept)}")
        print(f"  right among the others      {shares.text(right, among & ~kept)}")
        print(
            f"  certified is better by      {shares.more(right, kept, right, among)} than all, {shares.more(right, kept, right, among & ~kept)} than the others"
        )
        print(f"  of our wrong numbers, share that is certified all the same: {shares.text(kept, among & ~right)}")
        print(
            f"  by chance: right {shares.text(hit, by_chance)}; certified {shares.text(sealed, by_chance)}; right among these {shares.text(hit, sealed)}"
        )
    usual = np.median((far / human)[on])
    guess = on & (np.round(far / usual) == human)
    print(
        f"by the distance alone ({usual:.1f} voxels per winding, the median of these very pairs): right {shares.text(guess, on)}"
    )
    print("simpler second opinions on the pairs between which we count one winding or more:")
    count = int(kept.sum())
    wide = far / np.maximum(found["apart"], 1)
    ways = {
        "our confidence, the surest pairs": surest(found["sure"].astype(float), some, count),
        "distance per winding nearest to the usual": surest(-np.abs(wide - np.median(wide[on])), some, count),
        "one line where the certificate asks a block": on & found["line"],
        "blocks, without asking for a gap or a length": on & found["plain"],
    }
    for name, flags in ways.items():
        print(
            f"  {name:46s} keeps {100 * flags.sum() / max(some.sum(), 1):5.1f} %, right {shares.text(right, flags)}; the certificate is better by {shares.more(right, kept, right, flags)}"
        )
    print("is it the easy places? pairs: our number right | share certified | right among the certified")
    z, spacing = first[:, 0], far / human
    tables = {
        "voxels from sheet to sheet": (spacing, SPACINGS),
        "windings apart, by people": (human, APART),
        "our confidence": (found["sure"], SURE),
        "our winding": (found["winding"], ZONES[:-1] + (999,)),
        "slices (sheetwalk was tuned on 8448 to 11520)": (((z >= TUNED[0]) & (z < TUNED[1])).astype(int), (0, 1, 2)),
    }
    for name, (value, edges) in tables.items():
        print(f"  {name}")
        for low, high in pairwise(edges):
            k = some & (value >= low) & (value < high)
            if k.any():
                print(
                    f"    {low:5.0f} to {high:5.0f}: {shares.text(right, k)} | {shares.text(kept, k)} | {shares.text(right, kept & k)}"
                )
    return {"on": on, "right": right, "kept": kept, "guess": guess}


def rays_beside(rays, first, second, human, group, flags, shares):
    """Print how the rays of the team's winding inference model do on the pairs that they can answer."""
    on, right, kept = flags["on"], flags["right"], flags["kept"]
    for close in (CLOSE, ALSO):
        said = [None] * len(first)
        for g in np.unique(group):
            k = np.flatnonzero(group == g)
            for q, lines in zip(k, rays.between(first[k], second[k], close)):
                said[q] = answer(lines)
        theirs, agreed, count = (np.array(part) for part in zip(*said))
        can = count > 0
        print(
            f"rays that pass both points within {close:.0f} voxels: {can.sum()} pairs have one, {shares.text(on, can)} of them on our windings"
        )
        print(f"  the team's model right, all pairs it answers  {shares.text(theirs == human, can)}")
        both = can & on
        print(
            f"  on the pairs that both can answer: the team's model {shares.text(theirs == human, both)}, ours {shares.text(right, both)}"
        )
        print(f"    ours is better by {shares.more(right, both, theirs == human, both)}")
        print(f"    certified: kept {shares.text(kept, both)}, right {shares.text(right, kept & both)}")
        best = surest(agreed + np.minimum(count, 99) / 1000, both, int((kept & both).sum()))
        print(
            f"    the team's model at the same share kept (its rays agree most): right {shares.text(theirs == human, best)}"
        )
        print(f"    certified is better than that by {shares.more(right, kept & both, theirs == human, best)}")
        three = both & (count >= 3) & (agreed >= 0.8)
        print(
            f"    the team's model where 80 % of three rays or more agree: kept {shares.text(three, both)}, right {shares.text(theirs == human, three)}"
        )
        for low, high in pairwise(APART):
            k = both & (human >= low) & (human < high)
            if k.any():
                print(
                    f"    {low} to {high - 1} windings apart: the team's model {shares.text(theirs == human, k)}, ours {shares.text(right, k)}, certified {shares.text(right, kept & k)}"
                )
        flags[f"rays{close:.0f}"] = np.stack([theirs, agreed, count])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("truth", choices=("rows", "fibres"))
    parser.add_argument("scroll")
    parser.add_argument("out", type=Path)
    parser.add_argument("fibres", type=Path, nargs="?")
    parser.add_argument(
        "--rays", default=f"{SPIRAL}/winding_inference", help="the store of the team's model, or a copy"
    )
    parser.add_argument("--save", type=Path, help="keep what was found about every pair in this file")
    args = parser.parse_args()
    scroll = volumes.Scroll.named(args.scroll)
    axis, sense = volumes.Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    windings = certify.Windings(args.out, axis, sense)
    sure = {n: certify.opened(place / "confidence.tif") for n, place in windings.places.items()}
    first, second, human, group = row_pairs(axis) if args.truth == "rows" else fibre_pairs(args.fibres, axis, sense)
    low, high = windings.extent()
    inside = (np.minimum(first[:, 0], second[:, 0]) > low + 40) & (np.maximum(first[:, 0], second[:, 0]) < high - 40)
    first, second, human, group = first[inside], second[inside], human[inside], group[inside]
    other = elsewhere(second)
    far = np.linalg.norm(second - first, axis=1)
    lines = [a + (b - a) * s for b in (second, other) for a in [first] for s in np.linspace(0, 1, 9)[:, None, None]]
    answers, read = asked(windings, scroll.surface, np.concatenate([a.reshape(-1, 3) for a in lines]))
    grids = answers, certificates(answers, certify.ONE), certificates(answers, certify.OPEN)
    print(f"{args.scroll}: {read / 1e6:.0f} MB of the surface prediction read around the pairs")
    found = judge(windings, sure, grids, first, second, group)
    moved = judge(windings, sure, grids, first, other, group)
    written, (number, place) = [], found.pop("steps")
    for n in np.unique(number):  # the points that were asked, in the files of the command, where it has been run
        if (windings.places[n] / "certificate.tif").exists():
            k, columns = place[number == n], windings.shape(n)[1]
            here = grids[1][n][k // columns // certify.BLOCK, k % columns // certify.BLOCK]
            written.append((tifffile.imread(windings.places[n] / "certificate.tif").reshape(-1)[k], here))
    if written:
        file, here = np.concatenate(written, 1)
        known = file != certify.UNKNOWN  # a run on a part of the scroll leaves the rest unknown
        print(
            f"  steps in a block for which the command wrote a value into certificate.tif: {known.sum()} of {len(known)},"
            f" the same value here: {(file == here)[known].sum()}, certified or not as here:"
            f" {((file >= certify.CERTIFIED) == ((here >= certify.CERTIFIED) & (here <= 100)))[known].sum()}"
        )
    del moved["steps"]
    shares = Shares(group)
    flags = report(found, moved, human, group, far, first, shares)
    if args.truth == "rows":
        rays_beside(Rays(args.rays), first, second, human, group, flags, shares)
    if args.save:
        np.savez(
            args.save,
            first=first,
            second=second,
            human=human,
            group=group,
            far=far,
            **found,
            **{f"moved_{k}": v for k, v in moved.items()},
            **{f"is_{k}": v for k, v in flags.items()},
        )


if __name__ == "__main__":
    main()
