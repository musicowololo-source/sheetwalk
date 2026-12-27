"""One winding number for every sheet crossing of a scroll.

The nodes of the graph are all the crossings of all rays. Three kinds of links say how the
numbers of two nodes differ:

- along a ray, where density and sideways walk agree: one winding, sometimes two
- along a ray, where they do not: several weak links, one for each number of windings that is
  likely at this density
- along a sheet, from one ray to a neighbouring one: the same winding

Following a sheet once around the axis leads to the next winding. The numbers therefore grow
by one at a half plane that starts on the axis, as they do in villa's spiral fit. In which
direction depends on the sense of the spiral, and only the right sense lets the links agree:
that is how the sense of a scroll is found.

How firm is a number? Everything is numbered again a few times, each time with the weight of every
link multiplied by chance. That is worth a new sample of the evidence. Where little holds the
numbers together they come out differently, and most of those that are wrong are found there. (The
recounts tell what to trust, not what is right: a vote among them was worse than the first count.)
"""

import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import repeat
from multiprocessing import get_context
from typing import NamedTuple

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from . import __version__, links, solver, store
from .volumes import Axis

RAY_WEIGHT = (8.0, 1.6, 0.5, 4.0)  # slope, zero, lowest and highest weight of a link by score
TWO_WEIGHT = 0.5  # links along a ray that count two windings
# What gaps hold where the link was refused: percent with 0, 1, 2... windings, by the density
# from which on the row is valid. Counted on three slabs of PHerc. Paris 4 along the spiral that
# villa's team fitted, up to its winding 65: as far as it agrees with the windings that people
# counted by hand.
OPEN = (
    (0.0, (80, 20, 0, 0, 0, 0, 0)),
    (0.3, (32, 67, 1, 0, 0, 0, 0)),
    (0.6, (10, 87, 3, 0, 0, 0, 0)),
    (0.9, (2, 83, 15, 0, 0, 0, 0)),
    (1.2, (1, 62, 36, 1, 0, 0, 0)),
    (1.5, (1, 50, 45, 4, 0, 0, 0)),
    (1.8, (1, 33, 55, 10, 1, 0, 0)),
    (2.2, (1, 16, 54, 26, 3, 0, 0)),
    (2.7, (1, 4, 38, 43, 12, 2, 0)),
    (3.3, (1, 3, 14, 43, 30, 8, 1)),
    (4.0, (1, 2, 6, 25, 40, 18, 8)),
    (5.0, (1, 4, 2, 3, 26, 26, 38)),
    (7.0, (0, 0, 0, 0, 0, 0, 0)),
)
OPEN_WEIGHT, OPEN_LEAST = 0.3, 3.0  # weight of such a link: 0.3 log(percent / 3)
# Every gap for itself most often holds one winding, but on average it holds more. Where many
# rays agree on the likeliest count, windings would get lost, so each one more is favoured by
# this factor. Chosen on z 8,448 to 11,520 of PHerc. Paris 4 by what people traced and counted.
FAVOUR = 4.0
SHEET_WEIGHT = (2.0, 2.0, 4)  # of a link whose two rays agree on n sheets: 2 + 2 n, n at most 4
RECOUNTS = 4  # times that everything is numbered with weights changed by chance
AROUND = (32, 8)  # crossings to which one is compared, of every so many
GROUP = 640.0  # voxels in the plane: size of the groups moved when all slabs are joined
BLOCK = 8  # slabs cut through at a time then
CORE = 600.0  # voxels around the axis from which the first winding is worked out
STRAY = 0.5  # percent of the crossings that may lie inside the first winding
WORKERS = 4
CLEAR = 0.5  # share of the links around the axis from which on the sheets contradict a published sense
NONE = np.iinfo(np.int16).min  # number of a crossing outside the main component
COUNT = "count_{}.npz"  # work file of each trial in the folder of a shard


def angles(points, axis, sense):
    """Angle around the axis in [0, 2 pi), growing outward along the spiral.

    This is the convention of the spiral fit: a "CW" scroll grows with atan2(y, x), an "ACW"
    one is mirrored in x first.
    """
    centre = axis(points[:, 0])
    y, x = points[:, 1] - centre[:, 0], points[:, 2] - centre[:, 1]
    return np.arctan2(y, x if sense == "CW" else -x) % (2 * np.pi)


def usual(group, values):
    """The most frequent value, or line of values, in every group, groups in rising order."""
    line, votes = np.unique(np.column_stack([group, values]), axis=0, return_counts=True)
    best = np.lexsort((votes, line[:, 0]))
    last = np.flatnonzero(np.diff(line[best, 0], append=-1))
    return line[best[last], 1:]


def passes(angle, a, b):
    """+1 where the way from node a to node b crosses the half plane towards growing angles."""
    turn = angle[b] - angle[a]
    return (turn < -np.pi).astype(np.int64) - (turn > np.pi).astype(np.int64)


def ray_links(offsets, level, score):
    """Links between neighbouring crossings of each piece: a, b, windings and weight."""
    first = np.ones(len(level), bool)
    first[offsets[:-1][np.diff(offsets) > 0]] = False
    b = np.flatnonzero(first)
    step = (level[b] - level[b - 1]).astype(np.int64)
    slope, zero, low, high = RAY_WEIGHT
    weight = np.clip(slope * (zero - score[b]), low, high)
    return b - 1, b, step, np.where(step == 1, weight, TWO_WEIGHT)


def open_gaps(offsets, seed, density):
    """Gaps at which rays were cut: the crossing after each and its row in the table."""
    b = offsets[1:-1][seed[1:] == seed[:-1]]
    row = np.searchsorted([edge for edge, _ in OPEN], density[b], side="right") - 1
    known = row < len(OPEN) - 1
    return b[known], row[known]


def open_links(gaps):
    """Links across those gaps: a, b, windings and weight."""
    b, row = gaps
    percent = np.array([share for _, share in OPEN[:-1]], float)
    percent *= FAVOUR ** np.arange(percent.shape[1])
    percent *= 100 / percent.sum(1, keepdims=True)
    weight = (OPEN_WEIGHT * np.log(np.maximum(percent, OPEN_LEAST) / OPEN_LEAST))[row]
    gap, step = np.nonzero(weight)
    return b[gap] - 1, b[gap], step, weight[gap, step]


def sheet_weight(votes):
    fixed, each, most = SHEET_WEIGHT
    return fixed + each * np.minimum(votes, most).astype(float)


def chance(trial, name, count):
    """Factors for the weights of so many links: 1 in trial 0, in the others by chance, 1 on average."""
    if not trial:
        return np.ones(count)
    return np.random.default_rng([trial, zlib.crc32(name.encode())]).exponential(1.0, count)


def _others(folder):
    """Links to shards made before this one: name -> crossing there, crossing here, votes."""
    with np.load(folder / "work.npz") as work:
        return {str(n): tuple(work[f"{k}{e}"] for k in ("i", "j", "votes")) for e, n in enumerate(work["others"])}


class Way(NamedTuple):
    """How a shard is made into a graph."""

    axis: Axis
    sense: str
    trial: int = 0  # see `chance`


class Shard:
    """Pieces and links of one shard, read from its work file."""

    def __init__(self, folder, way):
        with np.load(folder / "work.npz") as work:
            self.data = d = {k: work[k] for k in work.files}
        self.size = len(d["t"])
        self.points, self.ray = links.positions(d)
        self.angle = angles(self.points, way.axis, way.sense)
        # all links inside the shard: number of b - number of a should be `want`
        gaps = open_gaps(d["offsets"], d["seed"], d["density"])
        along = zip(ray_links(d["offsets"], d["level"], d["score"]), open_links(gaps))
        a, b, step, weight = (np.concatenate(both) for both in along)
        self.a, self.b = np.concatenate([d["i"], a]), np.concatenate([d["j"], b])
        self.want = np.concatenate([np.zeros(len(d["i"]), np.int64), step]) + passes(self.angle, self.a, self.b)
        self.weight = np.concatenate([sheet_weight(d["votes"]), weight])
        self.weight *= chance(way.trial, folder.name, len(self.weight))
        self.on_sheet = np.arange(len(self.a)) < len(d["i"])


def _solve_shard(folder, way):
    """Numbers and connected component of each crossing, and the weight of unsatisfied links."""
    s = Shard(folder, way)
    if not s.size:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), 0.0
    x, component = solver.solve(s.points, s.a, s.b, s.want, s.weight, s.on_sheet)
    return x, component, solver.complaint(x, s.a, s.b, s.want, s.weight)


def _groups(folder, way, x, near):
    """Groups of one shard for the cuts through the whole scroll, the links between them, and the shift
    that brings each to the numbers `near`, if there are any."""
    s = Shard(folder, way)
    if not s.size:
        return 0, np.zeros(0, np.int64), (np.zeros(0, np.int64),) * 3 + (np.zeros(0),), np.zeros(0, np.int64)
    cell = solver.regions(s.points * [0, 1, 1], GROUP)
    count, group = solver.groups(x, s.a, s.b, s.want, cell, s.on_sheet)
    between = solver.bundle(group[s.a], group[s.b], s.want - (x[s.b] - x[s.a]), s.weight, count)
    return count, group, between, np.zeros(count, np.int64) if near is None else usual(group, near - x)[:, 0]


def _polish(folder, way, x, outside):
    """Let single crossings of one shard move once more, now with the shards around it."""
    s, n = Shard(folder, way), len(x)
    here, number, want, weight = outside  # crossing here, number and difference of its neighbour
    y = np.concatenate([x, number]).astype(np.int64)
    solver.polish(
        y,
        np.concatenate([s.a, n + np.arange(len(here))]),
        np.concatenate([s.b, here]),
        np.concatenate([s.want, want]),
        np.concatenate([s.weight, weight]),
        free=np.arange(len(y)) < n,
    )
    return y[:n]


def _steps_around(folder, axis):
    """Weight of the sheet links that say: once around the axis, one winding further out, further in.

    One slab is numbered without the links across the half plane, so that nothing fixes how far
    a sheet has come after its way around the axis. The links across the half plane then show
    it. Every step of that way may slip by a winding, so the short ones near the axis count most.
    A sheet that came out anywhere else has slipped, and counts for neither.
    """
    s = Shard(folder, Way(axis, "CW"))
    turn = passes(s.angle, s.a, s.b)
    k = turn == 0
    x, component = solver.solve(s.points, s.a[k], s.b[k], s.want[k], s.weight[k], s.on_sheet[k])
    k = (turn != 0) & s.on_sheet & (component[s.a] == component[s.b])
    at = s.points[s.a[k]]
    weight = s.weight[k] / (np.linalg.norm(at[:, 1:] - axis(at[:, 0]), axis=1) + 50) ** 2
    step = (x[s.b] - x[s.a])[k] * turn[k]
    return weight[step == 1].sum(), weight[step == -1].sum(), weight.sum()


def find_sense(folders, axis, pool, log=print):
    """In which direction do the sheets run outward? Tried on the slabs with the most links."""
    size = [(f / "work.npz").stat().st_size for f in folders]
    best = np.argsort(size)[::-1][: max(4, len(folders) // 12)]
    out, back, total = np.sum(list(pool.map(_steps_around, [folders[k] for k in best], repeat(axis))), 0)
    share = dict(CW=round(float(out / max(total, 1e-9)), 3), ACW=round(float(back / max(total, 1e-9)), 3))
    log(f"once around the axis in {len(best)} slabs: {share['CW']:.1%} of the links say CW, {share['ACW']:.1%} ACW")
    return max(share, key=share.get), dict(slabs=len(best), share=share)


@contextmanager
def _workers():
    """Processes that count. None of them multiplies matrices, but as numpy is loaded its library for that takes
    memory for a thread on every core, on Windows more than 1 GB in each process with 24 cores."""
    key = "OPENBLAS_NUM_THREADS"
    asked = os.environ.get(key)
    os.environ[key] = asked or "1"
    try:
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
            yield pool
    finally:
        if asked is None:
            del os.environ[key]


def number(scroll, out, names, recounts=RECOUNTS, log=print):
    """Number the crossings of all shards and write the rays. Returns facts for the manifest."""
    folders, axis = [out / name for name in names], scroll.axis
    with _workers() as pool:
        found, around = find_sense(folders, axis, pool, log)
        sense = scroll.facts.get("sense") or found
        if sense != found and around["share"][found] > CLEAR:
            log(f"WARNING: the published sense is {sense}, but most sheets look like {found}")
        way, trials = Way(axis, sense), []
        x, component = _count(folders, way, pool, log)
        for trial in range(1, recounts + 1):
            log(f"numbered again with weights changed by chance, {trial} of {recounts}")
            trials.append(_count(folders, way._replace(trial=trial), pool, log, near=x)[0])
        size = np.bincount(np.concatenate(component))
        main = int(size.argmax())
        moved = _recounts(x, trials, [c == main for c in component])
        firm = list(pool.map(_firmness, folders, moved))
    log(f"{size[main]} of {size.sum()} crossings numbered together")
    shards = lambda: (Shard(folder, way) for folder in folders)
    lowest = innermost(np.concatenate([v[c == main] for v, c in zip(x, component)]))
    first = min(_number_at_axis(shards(), axis, x, component, main), lowest - 1)
    written = [
        write_rays(out, name, shard, v - first, c, main, m, f)
        for name, shard, v, c, m, f in zip(names, shards(), x, component, moved, firm)
    ]
    return dict(
        spiral_outward_sense=sense,
        trial=around,
        recounts=recounts,
        crossings=int(size.sum()),
        numbered_together=int(size[main]),
        **{k: int(sum(w[k] for w in written)) for k in written[0]},
    )


def _count(folders, way, pool, log, near=None):
    """What `solve_all` finds. It is kept beside the work files, from which a stopped run goes on."""
    files = [folder / COUNT.format(way.trial) for folder in folders]
    asked = repr((__version__, way.sense, way.trial, [folder.name for folder in folders]))
    kept = [dict(np.load(file)) for file in files if file.exists()]
    if len(kept) == len(files) and all(k["asked"] == asked for k in kept):
        return [k["x"].astype(np.int64) for k in kept], [k["component"] for k in kept]
    x, component = solve_all(folders, way, pool, log, near)
    for file, v, c in zip(files, x, component):
        np.savez(file, x=v.astype(np.int32), component=c, asked=asked)
    return x, component


def solve_all(folders, way, pool, log=print, near=None):
    """Numbers and components of the crossings of every shard, consistent through the scroll.

    near: numbers of all crossings that the answer is probably close to. They save time
    """
    done = list(pool.map(_solve_shard, folders, repeat(way)))
    x = [d[0] for d in done]
    first = np.append(0, np.cumsum([d[1].max() + 1 if len(d[1]) else 0 for d in done]))
    component = [d[1] + f for d, f in zip(done, first)]
    log(f"slabs numbered one by one, unsatisfied weight {sum(d[2] for d in done):.0f}")
    across = list(_across(folders, way))
    if not across:
        return x, component
    # one shift per component of each shard, then regions that slipped, then single crossings
    parts = [(component[p][i], component[q][j], want - (x[q][j] - x[p][i]), w) for p, q, i, j, want, w in across]
    joined, shift, _ = solver.merge(int(first[-1]), *(np.concatenate(c) for c in zip(*parts)))
    x = [v + shift[c] for v, c in zip(x, component)]
    x = _cut_everywhere(folders, way, x, across, pool, log, near)
    return _polish_everywhere(folders, way, x, across, pool), [joined[c] for c in component]


def _positions(folder):
    with np.load(folder / "work.npz") as work:
        return links.positions(work)[0]


def _across(folders, way):
    """Links between shards: p, q, crossing in p, crossing in q, difference asked for, weight."""
    place = {folder.name: k for k, folder in enumerate(folders)}
    angle = [angles(_positions(folder), way.axis, way.sense).astype(np.float32) for folder in folders]
    for q, folder in enumerate(folders):
        for name, (i, j, votes) in _others(folder).items():
            p = place.get(name)
            if p is None or not len(i):
                continue
            both = np.concatenate([angle[p][i], angle[q][j]])
            turn = passes(both, np.arange(len(i)), len(i) + np.arange(len(i)))
            yield p, q, i, j, turn, sheet_weight(votes) * chance(way.trial, name + folder.name, len(votes))


def _cut_everywhere(folders, way, x, across, pool, log, near=None):
    """Move groups of crossings of all slabs together until no better numbers for the groups exist."""
    found = list(pool.map(_groups, folders, repeat(way), x, near or repeat(None)))
    first = np.append(0, np.cumsum([f[0] for f in found]))
    parts = [(u + k, v + k, d, w) for (_, _, (u, v, d, w), _), k in zip(found, first)]
    for p, q, i, j, want, w in across:
        u, v = found[p][1][i] + first[p], found[q][1][j] + first[q]
        parts.append(solver.bundle(u, v, want - (x[q][j] - x[p][i]), w, int(first[-1])))
    u, v, d, w = (np.concatenate(c) for c in zip(*parts))
    y = np.concatenate([f[3] for f in found])
    log(f"joining the slabs: {len(y)} groups, {len(u)} links, unsatisfied weight {solver.complaint(y, u, v, d, w):.0f}")
    # a few slabs at a time while their neighbours stay, side by side, then others; what is left to do
    # with all slabs at once takes less time after that
    height = np.unique([_place(folder)[0] for folder in folders], return_inverse=True)[1]
    for shift in (0, BLOCK // 2):
        block = (height + shift) // BLOCK
        jobs = []
        for k in np.unique(block):
            lo, hi = first[np.flatnonzero(block == k)[[0, -1]] + [0, 1]]
            here = ((u >= lo) & (u < hi)) | ((v >= lo) & (v < hi))
            left = (d - (y[v] - y[u]))[here]
            jobs.append((lo, hi, pool.submit(solver.improve_part, u[here], v[here], left, w[here], lo, hi)))
        for lo, hi, job in jobs:
            y[lo:hi] += job.result()
    solver.improve(y, *solver.bundle(u, v, d, w, len(y)))
    solver.polish(y, u, v, d, w)
    log(f"unsatisfied weight {solver.complaint(y, u, v, d, w):.0f}")
    return [v + y[f[1] + k] for v, f, k in zip(x, found, first)]


def _place(folder):
    """z and tile of a shard, from its name."""
    z, tile = (folder.name.split("_") + ["0"])[1:3]
    return int(z), int(tile)


def _polish_everywhere(folders, way, x, across, pool):
    height = np.unique([_place(folder)[0] for folder in folders], return_inverse=True)[1]
    turn = 2 * np.array([_place(folder)[1] for folder in folders]) + height % 2
    for now in np.unique(turn):  # neighbours are never moved at the same time
        jobs = {}
        for k in np.flatnonzero(turn == now).tolist():
            out = [(j, x[p][i], want, w) for p, q, i, j, want, w in across if q == k]
            out += [(i, x[q][j], -want, w) for p, q, i, j, want, w in across if p == k]
            if out:
                outside = tuple(np.concatenate(c) for c in zip(*out))
                jobs[k] = pool.submit(_polish, folders[k], way, x[k], outside)
        for k, job in jobs.items():
            x[k] = job.result()
    return x


def _recounts(x, trials, there):
    """How many windings further out than x every recount puts a crossing, one column for each.

    A recount may begin anywhere, so it is shifted until most crossings, of those marked in `there`,
    stay where they are.
    """
    columns = []
    for trial in trials:
        moved = [other - v for other, v in zip(trial, x)]
        value, count = np.unique(np.concatenate([m[k] for m, k in zip(moved, there)]), return_counts=True)
        columns.append([np.clip(m - value[count.argmax()], -127, 127).astype(np.int8) for m in moved])
    return [np.stack(c, 1) for c in zip(*columns)] if columns else [np.zeros((len(v), 0), np.int8) for v in x]


def _firmness(folder, moved):
    """How firm the numbers of one shard are: percent of the cases, over all recounts and some of the
    crossings around it, in which a crossing moved together with the other one. None without recounts."""
    if not moved.shape[1]:
        return None
    if len(moved) < 2:
        return np.full(len(moved), 100, np.uint8)
    points = _positions(folder)
    some = np.sort(np.random.default_rng(0).permutation(len(moved))[: max(len(moved) // AROUND[1], 2)])
    near = cKDTree(points[some]).query(points, k=min(AROUND[0], len(some)))[1]
    return np.round(100 * (moved[some][near] == moved[:, None]).mean((1, 2))).astype(np.uint8)


def innermost(number):
    """The lowest number that is more than a stray one.

    In a crushed core more windings are found at some heights than at others. The first of them
    lies inside the one that is nearest to the axis elsewhere.
    """
    return int(np.percentile(number, STRAY, method="lower"))


def _number_at_axis(shards, axis, x, component, main):
    """The number a winding of radius zero would have: the inner numbers, continued inward."""
    radius, turns = [], []
    for s, v, c in zip(shards, x, component):
        r = np.linalg.norm(s.points[:, 1:] - axis(s.points[:, 0]), axis=1)
        inner = (c == main) & (r < CORE)
        radius.append(r[inner])
        turns.append(v[inner] + s.angle[inner] / (2 * np.pi))
    radius, turns = np.concatenate(radius), np.concatenate(turns)
    ring = (radius / 50).astype(int)
    seen = [k for k in range(1, int(CORE / 50)) if (ring == k).sum() >= 50]
    if len(seen) < 3:
        return 0
    middle = np.array([(np.median(radius[ring == k]), np.median(turns[ring == k])) for k in seen])
    return int(round(np.polyfit(*middle.T, 1)[1]))


@nb.njit(cache=True)
def _order(seed, component, x, passed):
    """Rays from the numbered crossings: the level of a crossing counts the windings from the first.

    Between two crossings it can grow by more than one, where a sheet was not seen. A sheet that
    is met twice counts once (papyrus can split in its two layers). A new ray begins where the
    numbers fall or the component changes: the fit is never told that windings run backwards.
    Returns the ray and the level of every crossing, ray -1 for those left out.
    """
    ray, level = np.full(len(x), -1, np.int64), np.zeros(len(x), np.int64)
    n, last, turns = -1, -1, 0
    for k in range(len(x)):
        if last >= 0 and seed[k] == seed[last] and component[k] == component[last]:
            turns += passed[k]
            step = x[k] - x[last] - turns
            if step == 0:
                continue
            if step > 0:
                ray[k], level[k], last, turns = n, level[last] + step, k, 0
                continue
        n += 1
        ray[k], last, turns = n, k, 0
    return ray, level


def write_rays(out, name, shard, x, component, main, moved, firm):
    """The final arrays of one shard. Returns counts for the manifest."""
    d = shard.data
    passed = np.zeros(shard.size, np.int64)
    k = np.arange(1, shard.size)
    passed[1:] = passes(shard.angle, k - 1, k)
    ray, level = _order(d["seed"][shard.ray], component, x, passed)
    length = np.bincount(ray[ray >= 0]) if (ray >= 0).any() else np.zeros(0, np.int64)
    keep = np.flatnonzero((ray >= 0) & (length[ray] >= 2))
    counts = dict(rays=0, crossings_written=0, rays_with_four=0, repeated=int((ray < 0).sum()))
    if not len(keep):
        return counts
    offsets = np.append(0, np.cumsum(length[length >= 2]))
    size = np.diff(offsets)
    # level 0 is the crossing nearest to the seed, whose own number is the seed's winding
    order = np.lexsort((np.abs(d["t"][keep]), np.repeat(np.arange(len(size)), size)))
    zero = keep[order[offsets[:-1]]]
    rays = dict(
        origin=d["origin"][shard.ray[zero]],
        step=d["step"][shard.ray[zero]],
        offsets=offsets,
        t=d["t"][keep],
        level=level[keep] - np.repeat(level[zero], size),
        seed_winding=np.where(component[zero] == main, x[zero], NONE),
        winding=np.where(component[keep] == main, x[keep], NONE),
    )
    if firm is not None:
        rays.update(firmness=firm[keep], recounts=moved[keep])
    store.write_shard(out, name, rays)
    return dict(counts, rays=len(size), crossings_written=len(keep), rays_with_four=int((size >= 4).sum()))
