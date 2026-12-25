"""A certificate for winding numbers: where the surface prediction itself says that the next winding is the next sheet.

`make` gives every sheet a number, and the confidence of `unroll` tells whether a surface stays on its sheet. Whether
two neighbouring windings are neighbouring sheets is asked here a second time, in the simplest way there is. From
every point of winding n a straight line goes along the normal of the surface to the piece of winding n + 1 opposite,
and the sheets that the surface prediction shows along it are counted. A line says "one step" if no sheet lies in
between and the prediction is interrupted on the way: two windings on one predicted sheet do not pass.

certificate.tif          in the folder of every winding, for every point of its grid: the percentage of the lines around
                         it that say "one step", 255 where fewer than three lines could be drawn. The lines of 4 x 4
                         points (72 voxels) are counted together and have one value. From 80 on the step is certified
certified_windings.json  rows of points from winding to winding in which every step is certified, at the heights and
                         in the directions of `relative_windings.json` and in its format
certified.csv            for every winding how much of its papyrus has a certified step

The surface prediction is read once, going up, and only the chunks that a line passes. The lines are worked on in
parts of 96 voxels along the scroll, and a scroll that is wider than PHerc. Paris 4 in bands side by side, so that the
chunks that are held fit into 4 GB. The work files of the finished parts stay until all are done, so a stopped run goes
on where it was.

The certificate marks numbers, it does not repair them. And it is no proof: the count and the lines read the same
surface prediction, so a sheet that the prediction does not show is missed by both.
"""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numba as nb
import numpy as np
import tifffile
from scipy.spatial import cKDTree

from . import reading, rows
from .inputs import facts
from .kernels import BRICK, BRICK_BYTES, Mask, _surface_at
from .numbering import angles
from .unroll import _work_folder, normals
from .volumes import WORKERS, Ring, load_bricks

LONGEST = 96.0  # voxels: no line is longer
BESIDE = 14.0  # voxels that the nearest point of the next winding may lie beside the line
ASLANT = 0.5  # cosine of the largest angle between the two surfaces, 60 degrees
STEP = 0.5  # voxels from one reading of the prediction to the next
JOINED, SHORTEST = 1.0, 1.0  # voxels: runs of the prediction so close together are one, shorter ones do not count
ENDS = 4.0  # voxels from both ends of a line beyond which the middle of a run is a sheet in between
LEAST = 3.0  # voxels: a shorter line never says "one step"
BLOCK = 4  # points of the grid in both directions that share one value of the certificate
FEWEST = 3  # lines in a block without which nothing can be said
CERTIFIED, UNKNOWN = 80, 255  # percent of the lines from which on a step is certified; "cannot be said"
PART = 96  # voxels along the scroll that are worked on at once
PLANE = 5.0e7  # square voxels across the scroll that are worked on at once: PHerc. Paris 4 has 4.4e7, all are one band
ABOVE, ASIDE = 12.0, 12.0  # voxels from the line of a row within which a point of a winding is taken for it
SHORTEST_ROW = 3  # points
WORK = "certify_work"
ONE, OPEN = 1, 2  # what a line says: "one step", and "no sheet in between" whatever else is true


@nb.njit(nogil=True)
def _reading(mask, a, d, length):
    """One line read from a along d: the sheets in between, and whether the prediction is interrupted on the way."""
    count = int(length / STEP) + 1
    step = length / max(count - 1, 1)
    # the run that is open: its first reading and the one after its last; and the one after the last run that counted
    first, beyond, kept = -1, 0, 0
    between, gap = 0, False
    for i in range(count + 1):
        on = i < count and _surface_at(mask, a[0] + i * step * d[0], a[1] + i * step * d[1], a[2] + i * step * d[2])
        if first >= 0 and (i == count or (on and (i - beyond) * step > JOINED)):
            if (beyond - first) * step >= SHORTEST:
                if (first - kept) * step > JOINED:
                    gap = True
                middle = 0.5 * (first + beyond) * step
                if ENDS < middle < length - ENDS:
                    between += 1
                kept = beyond
            first = -1
        if on:
            if first < 0:
                first = i
            beyond = i + 1
    return between, gap or (count - kept) * step > JOINED


@nb.njit(parallel=True, cache=True)
def read_lines(mask, start, way, length):
    """What every line says: OPEN if no sheet lies in between, and ONE too if it is interrupted and long enough."""
    out = np.zeros(len(start), np.uint8)
    for q in nb.prange(len(start)):
        between, gap = _reading(mask, start[q], way[q], length[q])
        if between == 0:
            out[q] = OPEN + (ONE if gap and length[q] >= LEAST else 0)
    return out


def opened(file):
    """One image of a tifxyz folder, read from the file when it is used wherever that can be done."""
    try:
        return tifffile.memmap(file, mode="r")
    except ValueError:  # compressed, by another program
        return tifffile.imread(file)


class Windings:
    """The grids of all unrolled windings of a scroll. Their points are read from the files a few rows at a time."""

    def __init__(self, folder, axis, sense):
        self.axis, self.sense, self.places, self.images, self.heights = axis, sense, {}, {}, {}
        for number, place in reading.places(folder):
            if not (place / "z.tif").exists():
                continue
            self.places[number] = place
            z = np.asarray(opened(place / "z.tif"))
            self.heights[number] = np.where(z > 0, z, np.inf).min(1), np.where(z > 0, z, -np.inf).max(1)
        self.forget()

    def forget(self):
        """Open the files anew: what was read of a file stays in memory for as long as it is open."""
        for number, place in self.places.items():
            self.images[number] = [opened(place / f"{c}.tif") for c in "zyx"]

    def shape(self, number):
        return self.images[number][0].shape

    def extent(self):
        """The lowest and the highest point of all windings along the scroll."""
        low = [first[np.isfinite(first)].min(initial=np.inf) for first, _ in self.heights.values()]
        high = [last[np.isfinite(last)].max(initial=-np.inf) for _, last in self.heights.values()]
        return min(low, default=np.inf), max(high, default=-np.inf)

    def bands(self, most):
        """Ranges of y that together hold all windings, each with at most so many square voxels across the scroll."""
        boxes = np.array([json.loads((place / "meta.json").read_text())["bbox"] for place in self.places.values()])
        (x0, y0, _), (x1, y1, _) = boxes[:, 0].min(0), boxes[:, 1].max(0)
        edges = np.linspace(y0, y1, int(np.ceil((x1 - x0) * (y1 - y0) / most)) + 1)
        return list(zip([-np.inf, *edges[1:-1]], [*edges[1:-1], np.inf]))

    def between(self, number, low=-np.inf, high=np.inf):
        """Of one winding between two heights: place in the grid, points z y x, unit normals, and turns since it began."""
        first, last = self.heights[number]
        found = np.flatnonzero((last >= low) & (first < high))
        if not len(found):
            return None
        top, columns = max(found[0] - 1, 0), self.shape(number)[1]
        points = np.stack([np.asarray(i[top : found[-1] + 2], np.float64) for i in self.images[number]], -1)
        points[(points <= 0).any(-1)] = np.nan
        with np.errstate(invalid="ignore"):
            across = normals(points, self.sense)
            i, j = np.nonzero((points[..., 0] >= low) & (points[..., 0] < high) & (np.abs(across).sum(-1) > 0.5))
        turn = angles(points[i, j], self.axis, self.sense) / (2 * np.pi)
        # a winding goes on for a little after it has come around: there its turn is more than one
        late = j > columns / 2
        turn += ((turn < 0.25) & late).astype(float) - ((turn > 0.75) & ~late)
        return (top + i) * columns + j, points[i, j], across[i, j], turn


class Layers:
    """The chunks of the surface prediction that lines pass through, one bit per voxel, between heights that only go up."""

    def __init__(self, surface):
        if any(c % BRICK for c in surface.chunks):
            raise ValueError(f"unsupported chunks of the surface prediction: {surface.chunks}")
        self.surface, self.there = surface, set()
        height = surface.chunks[0]
        layers = (int(PART + 2 * LONGEST) // height + 2) * height // BRICK
        self.ring = Ring(layers, [-(-n // BRICK) for n in surface.shape[1:]], [(BRICK_BYTES,)])

    def hold(self, low, high, chunks):
        """Make these chunks i, j, k readable, all of them between two heights. What lies below is given up."""
        height, grid = self.surface.chunks[0], self.surface.grid()
        first, last = max(int(low) // height, 0), min(-(-int(high) // height), grid[0])
        self.ring.drop_below(first * height // BRICK)
        self.there = {c for c in self.there if c[0] >= first}
        new = [c for c in chunks if c not in self.there and first <= c[0] < last and c[1] < grid[1] and c[2] < grid[2]]
        new = [c for c in new if min(c) >= 0]
        for i in {c[0] for c in new}:
            self.ring.held |= set(range(i * height // BRICK, (i + 1) * height // BRICK))
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(partial(load_bricks, self.surface, self.ring), new))
        self.there |= set(new)
        return Mask(self.ring.data[0], self.ring.index, first * height, min(last * height, self.surface.shape[0]))


def opposite(a, across, turn, points, normal, turns):
    """Direction and length of the line from each point a of one winding to another winding, NaN where there is none.

    a, across, turn: points of a winding, their normals and turns; points, normal, turns: the same of the other winding
    """
    tree, sides, reach = cKDTree(points), {}, LONGEST + BESIDE

    def nearest(places):
        away, i = tree.query(places, distance_upper_bound=reach, workers=-1)
        i = np.minimum(i, len(points) - 1)
        # the two ends of a winding lie on top of each other: only the one that is as far around as a counts
        for late in (False, True):
            k = np.flatnonzero(np.isfinite(away) & (np.abs(turns[i] - turn) > 0.5) & ((turn > 0.5) == late))
            if not len(k):
                continue
            if late not in sides:
                side = np.flatnonzero(turns >= 0.25 if late else turns < 0.75)
                sides[late] = side, cKDTree(points[side]) if len(side) else None
            side, half = sides[late]
            away[k] = np.inf
            if half is not None:
                away[k], j = half.query(places[k], distance_upper_bound=reach, workers=-1)
                i[k] = side[np.minimum(j, len(side) - 1)]
        return i, np.isfinite(away)

    i, there = nearest(a)
    # the place on the line beside the nearest point, and what is nearest to that
    foot = a + ((points[i] - a) * across).sum(1, keepdims=True) * across
    i, again = nearest(np.where(there[:, None], foot, a))
    to, slant = points[i] - a, (across * normal[i]).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        length = (to * normal[i]).sum(1) / slant  # to where the line meets the tangent plane of the other surface
    beside = np.linalg.norm(to - (to * across).sum(1, keepdims=True) * across, axis=1)
    good = there & again & (np.abs(slant) >= ASLANT) & (np.abs(length) <= LONGEST) & (beside <= BESIDE)
    return np.sign(length)[:, None] * across, np.where(good, np.abs(length), np.nan)


def lines(windings, part, z_range, wanted=None):
    """The points of all windings in one part, each with the line to the next winding.

    wanted: tells which of an array of points are asked about (default: all)
    Returns winding, place in its grid, point, direction of the line, and its length, NaN where there is no line.
    """
    low, high, reach = part * PART - 0.5, (part + 1) * PART - 0.5, LONGEST + BESIDE
    found = {n: windings.between(n, low - reach, high + reach) for n in windings.images}
    out = []
    for number, here in found.items():
        if here is None:
            continue
        place, points, across, turn = here
        own = (points[:, 0] >= max(low, z_range[0])) & (points[:, 0] < min(high, z_range[1]))
        if wanted is not None and own.any():
            own[own] = wanted(points[own])
        if not own.any():
            continue
        way, length = np.zeros((own.sum(), 3)), np.full(own.sum(), np.nan)
        if found.get(number + 1) is not None and len(found[number + 1][0]):
            way, length = opposite(points[own], across[own], turn[own], *found[number + 1][1:])
        out.append((np.full(own.sum(), number), place[own], points[own], way, length))
    if not out:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return tuple(np.concatenate(column) for column in zip(*out))


def chunks_of(start, way, length, surface):
    """The chunks i, j, k of the surface prediction that these lines pass through, or lie next to."""
    size = np.array(surface.chunks)
    ends = np.stack([start, start + length[:, None] * way])
    low, high = (np.floor((side(ends, 0).clip(0) + 0.5) / size).astype(np.int64) for side in (np.min, np.max))
    found, most = set(), int(LONGEST // size.min()) + 2
    for offset in np.ndindex(most, most, most):
        i, j, k = np.minimum(low + offset, high).T
        keys = np.unique((i * 2**20 + j) * 2**20 + k)
        found |= set(zip((keys >> 40).tolist(), (keys >> 20 & 0xFFFFF).tolist(), (keys & 0xFFFFF).tolist()))
    return found


def said(windings, layers, part, z_range, wanted=None):
    """Winding and place of the points of one part, and what the line of each says: OPEN, ONE or both, 255 without a line."""
    number, place, start, way, length = lines(windings, part, z_range, wanted)
    drawn = np.isfinite(length)
    out = np.full(len(number), UNKNOWN, np.uint8)
    if drawn.any():
        start, way, length = start[drawn], way[drawn], length[drawn]
        reach = part * PART - LONGEST, (part + 1) * PART + LONGEST
        out[drawn] = read_lines(layers.hold(*reach, chunks_of(start, way, length, layers.surface)), start, way, length)
    return number, place, out


def blocks(shape, place, answer):
    """Block of each place in a grid of this shape, and for every block: points, lines, lines that say "one step"."""
    across = -(-shape[1] // BLOCK)
    block = place // shape[1] // BLOCK * across + place % shape[1] // BLOCK
    count = lambda which: np.bincount(block[which], minlength=-(-shape[0] // BLOCK) * across)
    return block, np.stack(
        [count(slice(None)), count(answer != UNKNOWN), count((answer != UNKNOWN) & (answer & ONE > 0))]
    )


def percent(counts):
    """The certificate of every block from its numbers of points, lines and lines that say "one step"."""
    _, drawn, one = counts.astype(float)
    return np.where(drawn >= FEWEST, np.round(100 * one / np.maximum(drawn, 1)), UNKNOWN).astype(np.uint8)


def spread(value, shape):
    """The value of its block for every point of a grid of this shape. VC3D takes no image that is coarser than the grid."""
    return value.repeat(BLOCK, 0).repeat(BLOCK, 1)[: shape[0], : shape[1]]


def certified_rows(windings, values, z_range, every=rows.EVERY, around=rows.AROUND):
    """Name, points z y x and winding numbers of rows across the scroll in which every step is certified.

    values: the certificate of every winding, one value for a block
    """
    heights, chosen = np.arange(z_range[0] + every / 2, z_range[1], every), []
    for number in windings.images if len(heights) else ():
        here = windings.between(number, heights[0] - ABOVE, heights[-1] + ABOVE)
        if here is None:
            continue
        place, points, _, turn = here
        level = np.round((points[:, 0] - heights[0]) / every).astype(int)
        # rows of neighbouring heights are laid in the gaps of each other, as in `rows`
        line = np.round(turn * around - level % 2 / 2).astype(int)
        radius = np.linalg.norm(points[:, 1:] - windings.axis(points[:, 0]), axis=1)
        aside = radius * np.abs(np.sin(2 * np.pi * (turn - (line + level % 2 / 2) / around)))
        # where a winding has come around it lies on the next one, which has its own point there: that part is left out
        k = (np.abs(points[:, 0] - heights[0] - level * every) < ABOVE) & (aside < ASIDE) & (line // around == 0)
        k, columns = np.flatnonzero(k), windings.shape(number)[1]
        value = values[number][place[k] // columns // BLOCK, place[k] % columns // BLOCK]
        chosen.append(np.column_stack([level[k], line[k], np.full(len(k), number), aside[k], value, points[k]]))
    if not chosen:
        return
    chosen = np.concatenate(chosen)
    chosen = chosen[np.lexsort(chosen[:, 3::-1].T)]
    # of every sheet the point nearest to the line
    chosen = chosen[np.append(True, (np.diff(chosen[:, :3], axis=0) != 0).any(1))]
    level, direction, sheet, _, value = chosen[:, :5].T
    same = (np.diff(level) == 0) & (np.diff(direction) == 0)
    joined = same & (np.diff(sheet) == 1) & (value[:-1] >= CERTIFIED) & (value[:-1] != UNKNOWN)
    row = np.cumsum(np.append(True, ~joined))
    part = row - np.maximum.accumulate(np.where(np.append(True, ~same), row, 0))
    for k in np.split(np.arange(len(row)), np.flatnonzero(~joined) + 1):
        if len(k) < SHORTEST_ROW:
            continue
        angle = (direction[k[0]] + level[k[0]] % 2 / 2) / around * 360
        name = f"z{heights[int(level[k[0]])]:05.0f}_{angle:03.0f}" + (f"_{part[k[0]]}" if part[k[0]] else "")
        yield name, chosen[k, 5:], sheet[k].astype(int)


def certify(scroll, folder, z_range=None, log=print):
    """Write the certificate of all unrolled windings in `folder`. Returns the share of their papyrus with a certified step."""
    folder = Path(folder)
    windings = Windings(folder, scroll.axis, facts(folder)["spiral_outward_sense"])
    low, high = windings.extent()
    z_range = [max(low, z_range[0]), min(high + 1, z_range[1])] if z_range else [low, high + 1]
    shapes = {str(n): list(windings.shape(n)) for n in windings.images}
    settings = {"z": [float(z) for z in z_range], "windings": shapes, "part": PART, "block": BLOCK, "plane": PLANE}
    work = _work_folder(folder / WORK, settings)
    parts = range(int(z_range[0] + 0.5) // PART, int(z_range[1] + 0.5) // PART + 1) if high >= low else ()
    bands = windings.bands(PLANE) if parts else []
    for band, (left, right) in enumerate(bands):
        layers = Layers(scroll.surface)  # what the band before held is given up
        inside = (lambda p, a=left, b=right: (p[:, 1] >= a) & (p[:, 1] < b)) if len(bands) > 1 else None
        for part in parts:
            file = work / f"{band}_{part:05d}.npz"
            if file.exists():
                continue
            number, place, answer = said(windings, layers, part, z_range, inside)
            windings.forget()
            found = [
                (n, *blocks(windings.shape(n), place[number == n], answer[number == n])) for n in np.unique(number)
            ]
            counts = [np.stack([np.full(len(b), n), b, *c[:, b]]) for n, _, c in found for b in [np.flatnonzero(c[0])]]
            half = file.with_suffix(".part.npz")
            np.savez(
                half, counts=np.concatenate(counts, 1).astype(np.uint32) if counts else np.zeros((5, 0), np.uint32)
            )
            half.rename(file)
            drawn = answer != UNKNOWN
            log(
                f"z {part * PART} to {(part + 1) * PART}{f', band {band + 1} of {len(bands)}' if len(bands) > 1 else ''}: "
                f"{drawn.sum()} lines from {len(answer)} points, "
                f"{(answer[drawn] & ONE > 0).mean() if drawn.any() else 0:.0%} of them say one step"
            )
        del layers
    counts = np.concatenate(
        [np.load(f)["counts"] for f in sorted(work.glob("[0-9]*[0-9].npz"))] or [np.zeros((5, 0))], 1
    )
    values, table, voxel = {}, [], scroll.facts.get("voxel_size_um")
    for number, place in windings.places.items():
        shape = windings.shape(number)
        total = np.zeros((3, -(-shape[0] // BLOCK), -(-shape[1] // BLOCK)), np.int64)
        mine = counts[:, counts[0] == number].astype(np.int64)
        np.add.at(total.reshape(3, -1), (slice(None), mine[1]), mine[2:])
        values[number] = percent(total)
        tifffile.imwrite(place / "certificate.tif", spread(values[number], shape), compression=None)
        step = 1 / json.loads((place / "meta.json").read_text())["scale"][0]
        area = (step * voxel / 1e4) ** 2 if voxel else np.nan  # cm2 of papyrus for which one point stands
        shown = values[number] != UNKNOWN
        table.append(
            (number, total[0].sum(), total[0][shown].sum(), total[0][shown & (values[number] >= CERTIFIED)].sum(), area)
        )
    with open(folder / "certified.csv", "w") as text:
        text.write("winding,papyrus_cm2,can_be_said_percent,certified_percent\n")
        for number, points, shown, sure, area in table:
            shares = (100 * shown / max(points, 1), 100 * sure / max(points, 1))
            text.write(f"{number},{points * area:.1f},{shares[0]:.1f},{shares[1]:.1f}\n")
    written = rows.write(certified_rows(windings, values, z_range), folder / "certified_windings.json")
    points, shown, sure = (sum(line[k] for line in table) for k in (1, 2, 3))
    log("{} rows of certified steps with {} numbered points".format(*written))
    log(
        f"a certified step under {sure / max(points, 1):.1%} of the papyrus, and under {sure / max(shown, 1):.1%} "
        f"of the {shown / max(points, 1):.1%} where it can be said"
    )
    shutil.rmtree(work)
    return sure / max(points, 1)
