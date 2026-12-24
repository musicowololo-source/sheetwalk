"""Pictures of the unrolled windings the way one reads them: the papyrus, and the ink on it.

The writing is on the side that faces the axis, and a text begins at the outer end of its
scroll. So from left to right a line runs inward, against the columns of a winding, and the
sense of the spiral tells which end of the scroll is its top.
"""

import re
from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from . import view
from .contour import OVERLAP
from .inputs import facts, read_surface
from .layers import Chunks, finer, sample
from .unroll import FOLDER, normals

Image.MAX_IMAGE_PIXELS = None  # they are large, and our own
PIXEL = 9.4  # um; the public ink detectors for whole scrolls are made for this
LAYERS = 17
SIDE, OVER = 640, 128  # pixels: edge of the blocks that are worked on, and what two of them share
TOGETHER, ROWS, AHEAD = 1e9, 4, 2  # pixels of the windings drawn at the same time; rows of blocks; blocks fetched ahead
STRIP = 1.5e8  # pixels of a strip of several windings; a larger one is made smaller
BLANK = {"papyrus": 0}  # where there is nothing; the others are white there
PAGE = (244, 226, 190), (150, 118, 78), (28, 22, 18)  # colours of bright and dark papyrus, and of ink
LIT, MIDDLE, FAINT, FULL, DARKEST = 16, 0.62, 0.85, 0.15, 0.88  # its light: coarseness, mean; ink: from and to, cover
COARSER, GAP, SHAPE = 3, 8, 1.5  # overview: halvings of the scan, pixels between windings, width over height
Strip = namedtuple("Strip", "number points low at start end")  # a winding, and where and how far its ends are moved
SEAM = 0.1  # the last columns of a winding that lie on the next one as well are among this share of them
SAME = 3.0  # voxels that two surfaces of one and the same sheet lie apart at most
TURN, LEAST = (40, 0.2), 0.6  # once around is as far as one winding earlier, give or take so many points or this share
TORN = 1.3  # a hole is not bridged if its two sides lie so many times as far apart as they should
STEADY, FADE = 8.0, 40  # joining windings: rows over which the way along is smoothed, pixels in which one fades out


def pictures(scroll, folder, z_range=None, windings=None, detectors=None):
    """Yields the number of every unrolled winding, and pictures of it by name.

    "papyrus" is the brightness of the scan on the surface. The others are made by detectors: by
    name, functions from a stack of layers, the outermost first, to a picture from 0 to 1.
    """
    chunks, pixel = Chunks(view.scan(scroll)), PIXEL / scroll.facts["voxel_size_um"]
    group, size = [], 0
    for number, place in places(folder, windings):
        points, step = between(place, z_range)
        if min(points.shape[:2]) < 3:
            continue
        shape = tuple(int((n - 1) * step / pixel) + 1 for n in points.shape[:2])
        size += np.prod(shape)
        if group and size > TOGETHER:
            yield from _together(group, chunks, pixel, scroll.axis, facts(folder)["spiral_outward_sense"], detectors)
            group, size = [], np.prod(shape)
        group.append((number, points, step / pixel, shape))
    yield from _together(group, chunks, pixel, scroll.axis, facts(folder)["spiral_outward_sense"], detectors)


def _together(group, chunks, pixel, axis, sense, detectors):
    """Pictures of windings that lie side by side in the scroll, so that each part of the scan is fetched once.

    group: for every winding its number, points, pixels from one point to the next, and height and width in pixels
    """
    offsets = np.arange(LAYERS // 2, -LAYERS // 2, -1) * pixel if detectors else np.zeros(1)
    detectors = dict(papyrus=lambda layers: layers[len(layers) // 2].astype(np.float32), **(detectors or {}))
    blank = {name: BLANK.get(name, 1) for name in detectors}
    pages = {
        number: {name: np.full(shape, value, np.float16) for name, value in blank.items()}
        for number, _, _, shape in group
    }
    blocks, wide = [], max(shape[1] for *_, shape in group) / SIDE
    for number, points, step, shape in group:
        for top, left in product(*(range(0, max(n - OVER, 1), SIDE - OVER) for n in shape)):
            at = tuple(slice(a, min(a + SIDE, n)) for a, n in zip((top, left), shape))
            part = points[tuple(slice(int(s.start / step), int(s.stop / step) + 1) for s in at)]
            part = part[np.isfinite(part[..., 0])]
            if len(part):
                z, y, x = part.mean(0)
                y, x = (y, x) - axis(z)
                # a few rows of blocks at a time, and in them what lies in one direction from the axis
                place = z // (ROWS * SIDE * pixel), int(wide * np.arctan2(y, x) / (2 * np.pi)), z // (SIDE * pixel)
                blocks.append((*place, number, at, points, step))
    blocks.sort(key=lambda block: block[:4])

    def layers(block):
        *_, at, points, step = block
        fine = finer(points, step, *(np.arange(s.start, s.stop) for s in at))
        return sample(fine, normals(fine, sense), chunks, offsets)

    for (*_, number, at, _, _), stack in ahead(layers, blocks):
        rows, columns = (_fade(s, n) for s, n in zip(at, pages[number]["papyrus"].shape))
        for name, detector in detectors.items():
            pages[number][name][at] += (detector(stack) - blank[name]) * rows[:, None] * columns
    for number, drawn in pages.items():
        yield number, {name: upright(page.astype(np.float32), sense) for name, page in drawn.items()}


def _fade(part, whole):
    """Weights of a block along one edge: where two of them overlap the one fades into the other."""
    weight, share = np.ones(part.stop - part.start, np.float32), np.linspace(0, 1, OVER, dtype=np.float32)
    if part.start > 0:
        weight[:OVER] = share
    if part.stop < whole:
        weight[-OVER:] = 1 - share
    return weight


def ahead(work, items):
    """Every item and what `work` makes of it. The next ones are worked on while one is in use."""
    with ThreadPoolExecutor(AHEAD) as pool:
        waiting = deque()
        for item in items:
            waiting.append((item, pool.submit(work, item)))
            if len(waiting) > AHEAD:
                item, ready = waiting.popleft()
                yield item, ready.result()
        for item, ready in waiting:
            yield item, ready.result()


def smaller(scroll, folder, z_range=None, windings=None):
    """How many times smaller a strip of these windings has to be than they are, to be no larger than STRIP."""
    surfaces = (between(place, z_range) for _, place in places(folder, windings))
    voxels = sum(points.shape[0] * points.shape[1] * step**2 for points, step in surfaces)
    return max(int(np.ceil((voxels / STRIP) ** 0.5 * scroll.facts["voxel_size_um"] / PIXEL)), 1)


def joined(scroll, folder, drawn, z_range=None, pixel=PIXEL):
    """Pictures of consecutive windings as one strip, because a line of text runs on from one to the next.

    drawn: by its number for every winding what `pictures` gave
    The last columns of a winding lie on the same papyrus as the first ones of the next. There the rows of
    both are moved along until they meet, less and less towards the middle of either winding, and the one
    picture fades into the other.
    """
    sense, parts, usual = facts(folder)["spiral_outward_sense"], [], None
    for number, place in places(folder):
        if number in drawn:
            points, step = between(place, z_range)
            low, wide = lowest_row(points, step), points.shape[1] / (1 + OVERLAP)
            rows, none = low + np.arange(len(points)), np.zeros(len(points))
            part = Strip(number, points, low, 0.0, (none, none), (none + wide, none))
            if parts and (found := seam(*parts[-1][1:3], points, low, step, usual)):
                way, first = found
                usual = np.median(way)
                rows_before = parts[-1].low + np.arange(len(parts[-1].points))
                last, by = (np.interp(rows_before, rows, line) for line in (way + first, (usual - way) / 2))
                parts[-1] = parts[-1]._replace(end=(last, by))
                start, end = (first, (way - usual) / 2), (first + wide, none)
                part = part._replace(at=parts[-1].at + usual, start=start, end=end)
            elif parts:
                part = part._replace(at=parts[-1].at + parts[-1].points.shape[1])
            parts.append(part)
    size = step * scroll.facts["voxel_size_um"] / pixel  # pixels from one point to the next
    names, lowest = list(drawn[parts[0].number]), min(part.low for part in parts)
    left = min(part.at + part.start[1].min() for part in parts)
    shapes = [drawn[part.number][names[0]].shape for part in parts]
    height = max(round((part.low - lowest) * size) + tall for part, (tall, _) in zip(parts, shapes))
    wide = max(int((p.at + max(p.end[1].max(), 0) - left) * size) + w + 1 for p, (_, w) in zip(parts, shapes))
    strips, total = np.zeros((len(names), height, wide), np.float32), np.zeros((height, wide), np.float32)
    for part, (tall, width) in zip(parts, shapes):
        raw = [upright(drawn[part.number][name], sense) for name in names]
        there, x = np.isfinite(part.points[..., 0]), (np.arange(width) + 0.5) / size
        column, top = np.minimum(x.astype(int), there.shape[1] - 1), round((part.low - lowest) * size)
        for i, row in enumerate(np.minimum(np.arange(tall) / size, len(there) - 1)):
            seen = there[int(row)][column]
            if not seen.any():
                continue
            ends = x[seen][[0, -1]]
            weight = seen * np.clip(np.minimum(x - ends[0], ends[1] - x) * size / FADE, 1e-3, 1)
            (first, by_first), (last, by_last) = ([line[int(row)] for line in side] for side in (part.start, part.end))
            both = OVERLAP * (last - first)  # columns that lie on the winding before as well
            by = np.interp(x, (first + both, (first + last) / 2, last), (by_first, 0, by_last))
            place = (part.at + x + by - left) * size
            to = slice(int(place[0]), int(place[-1]) + 1)
            middle = np.arange(to.start, to.stop) + 0.5
            total[top + i, to] += np.interp(middle, place, weight)
            for strip, picture in zip(strips, raw):
                strip[top + i, to] += np.interp(middle, place, weight * picture[i])
    return {
        name: upright(np.where(total > 0, strip / np.maximum(total, 1e-9), BLANK.get(name, 1)), sense)
        for name, strip in zip(names, strips)
    }


def seam(inner, before, outer, low, step, usual=None):
    """For every row of a winding, how many columns after the first one of the winding before it begins,
    and in which of its own columns the papyrus begins that lies on both. None if they meet nowhere.

    before, low: heights of the first rows of the two, in rows
    usual: how many columns it was one winding earlier, where that is known
    """
    begin, width, tall = max(low, before), max(int(SEAM * inner.shape[1]), 3), len(outer)
    width = min(width, outer.shape[1])
    rows = max(min(before + len(inner), low + tall) - begin, 0)
    inner, outer = inner[begin - before :][:rows], outer[begin - low :][:rows]
    there = np.isfinite(inner[..., 0])
    last = inner.shape[1] - there[:, ::-1].argmax(1)[:, None]
    longest = np.where(there.any(1), last[:, 0] - there.argmax(1), 0).max(initial=0)
    first = np.isfinite(outer[..., 0]).argmax(1)[:, None]
    ends = np.maximum(last - width, 0) + np.arange(width)
    starts = np.minimum(first, outer.shape[1] - width) + np.arange(width)
    a, b = np.take_along_axis(inner, ends[..., None], 1), np.take_along_axis(outer, starts[..., None], 1)
    away = np.linalg.norm(a[:, :, None] - b[:, None], axis=-1)
    away[np.isnan(away)] = np.inf
    nearest = away.argmin(2)
    toward, ahead = np.take_along_axis(b, nearest[..., None], 1) - a, np.gradient(a, axis=1)
    beside = (toward * ahead).sum(-1) / (ahead**2).sum(-1)
    apart = np.linalg.norm((toward - beside[..., None] * ahead)[..., 1:], axis=-1)
    found = ends + beside - np.take_along_axis(starts, nearest, 1)
    usual = usual or longest  # where found is near 0 instead, one winding lies on the other
    around = (found > LEAST * usual) & (np.abs(found - usual) < max(TURN[0], TURN[1] * usual))
    met = (away.min(2) < step) & (apart < SAME) & around
    found = np.where(met, found, np.nan)
    seen = met.any(1)
    if not seen.any():
        return None
    lines = np.nanmedian(found[seen], 1), first[seen, 0]
    lines = [np.interp(np.arange(low, low + tall), np.flatnonzero(seen) + begin, line) for line in lines]
    return [gaussian_filter1d(line, STEADY, mode="nearest") for line in lines]


def overview(scroll, folder, windings=None, join=False, files=None):
    """The whole papyrus as it lay before it was rolled: all unrolled windings side by side, or joined to one
    sheet. One pixel for every point of the surfaces, broken into lines that are read from the left to the right.

    files: more pictures to show like that, by name a function from the number of a winding to its file
    """
    chunks, sense, drawn, low = Chunks(view.scan(scroll, COARSER)), facts(folder)["spiral_outward_sense"], {}, {}
    for number, place in places(folder, windings):
        points, step = read_surface(place)
        at = (points + 0.5) / 2**COARSER - 0.5
        papyrus = sample(at, np.zeros_like(at), chunks, [0])[0].astype(np.float32)
        others = {name: upright(opened(file(number), papyrus.shape), sense) for name, file in (files or {}).items()}
        drawn[number], low[number] = dict(papyrus=papyrus, **others), lowest_row(points, step)
    pixel = step * scroll.facts["voxel_size_um"]
    if join:
        drawn = {n: {name: upright(part, sense) for name, part in parts.items()} for n, parts in drawn.items()}
        sheets = joined(scroll, folder, drawn, pixel=pixel)
    else:
        sheets, begin = {}, min(low.values())
        end = max(low[n] + len(parts["papyrus"]) for n, parts in drawn.items())
        for name in ("papyrus", *(files or {})):
            rows = {n: (low[n] - begin, end - low[n] - len(parts[name])) for n, parts in drawn.items()}
            pages = [
                np.pad(parts[name], (rows[n], (0, GAP)), constant_values=BLANK.get(name, 1))
                for n, parts in drawn.items()
            ]
            sheets[name] = upright(np.concatenate(pages, 1), sense)
    return {name: folded(sheet, BLANK.get(name, 1)) for name, sheet in sheets.items()}, pixel


def folded(sheet, blank):
    """A long sheet broken into lines, about as wide as high."""
    height, width = sheet.shape
    lines = max(round((width / (height + GAP) / SHAPE) ** 0.5), 1)
    if lines == 1:
        return sheet
    sheet = np.pad(sheet, ((0, GAP), (0, -width % lines)), constant_values=blank)
    return np.concatenate(np.split(sheet, lines, 1))


def opened(file, shape):
    """A picture that was saved before, made as small as this. White if there is none."""
    if not Path(file).exists():
        return np.ones(shape, np.float32)
    with Image.open(file) as picture:
        return np.asarray(picture.resize(shape[::-1], Image.Resampling.BOX), np.float32) / 255


def between(place, z_range):
    """The rows of a surface that reach into this range of slices, and the voxels between its points."""
    points, step = read_surface(place)
    if z_range:
        z = points[..., 0]
        points = points[((z >= z_range[0]) & (z < z_range[1])).any(1)]
    return bridged(points, step), step


def bridged(points, step):
    """The same surface without its smallest holes, those of one or two points in a row or a column."""
    around = np.pad(points, ((2, 2), (2, 2), (0, 0)), constant_values=np.nan)
    for (back, on), axis in product(((1, 1), (1, 2), (2, 1)), (0, 1)):
        before, after = np.roll(around, back, axis), np.roll(around, -on, axis)
        near = np.linalg.norm(after - before, axis=-1) < TORN * step * (back + on)
        between = np.where(near[..., None], before * on + after * back, np.nan)[2:-2, 2:-2] / (back + on)
        points = np.where(np.isnan(points), between, points)
    return points


def lowest_row(points, step):
    """The height of the first row of a surface, in rows."""
    return int(np.round(np.nanmedian(points[..., 0] / step - np.arange(len(points))[:, None])))


def places(folder, windings=None):
    """Numbers and folders of the unrolled windings, all or from the first to the last one given."""
    found = [(int(re.sub(r"\D", "", place.name)), place) for place in (Path(folder) / FOLDER).glob("w[0-9]*")]
    return sorted((n, place) for n, place in found if not windings or windings[0] <= n <= windings[1])


def upright(picture, sense):
    """From rows along z and columns outward to the way it is read."""
    return picture[::-1, ::-1] if sense == "CW" else picture[:, ::-1]


def page(papyrus, ink):
    """Both in one picture of half the size, the way a photograph would show them: dark ink on evenly lit papyrus."""
    there = shrunk(papyrus > 0, 2).astype(np.float32)
    papyrus, ink = shrunk(stretched(papyrus), 2) / np.maximum(there, 0.01), shrunk(ink, 2)
    # how bright it is around every place
    light, share = (resized(gaussian_filter(p[::LIT, ::LIT], 8), there.shape) for p in (papyrus * there, there))
    papyrus = np.clip(MIDDLE + papyrus - light / np.maximum(share, 0.01), 0, 1)
    ink = DARKEST * np.clip((FAINT - ink) / (FAINT - FULL), 0, 1)
    drawn = np.full((*there.shape, 3), 255, np.uint8)
    for k, (bright, dark, black) in enumerate(zip(*PAGE)):
        colour = dark + (bright - dark) * papyrus
        drawn[..., k][there > 0.5] = (colour + (black - colour) * ink)[there > 0.5]
    return drawn


def shrunk(picture, by):
    """The mean of every square of so many pixels. What is left over at the end is cut off."""
    height, width = (n // by for n in picture.shape)
    return picture[: height * by, : width * by].reshape(height, by, width, by).mean((1, 3))


def resized(picture, shape):
    return np.asarray(Image.fromarray(picture).resize(shape[::-1], Image.Resampling.BILINEAR))


def save(picture, file, pixel=PIXEL):
    """A picture with values from 0 to 1, or one in colours, with its true size."""
    dots = 25400 / pixel
    if picture.ndim == 2:
        picture = (np.clip(picture, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(picture).save(file, dpi=(dots, dots), quality=88)


def stretched(papyrus):
    """Brightness from 0 to 1, without the outermost hundredths."""
    low, high = np.percentile(papyrus[papyrus > 0], (1, 99.5)) if papyrus.any() else (0, 1)
    return np.clip((papyrus - low) / max(high - low, 1), 0, 1)
