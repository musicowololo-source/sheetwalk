"""Pictures of the unrolled windings the way one reads them: the papyrus, and the ink on it.

The writing is on the side that faces the axis, and a text begins at the outer end of its
scroll. So from left to right a line runs inward, against the columns of a winding, and the
sense of the spiral tells which end of the scroll is its top.
"""

import re
from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from itertools import count, product
from pathlib import Path

import numba as nb
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from . import view
from .contour import OVERLAP
from .inputs import facts, read_surface
from .layers import Chunks, finer, sample, strongest
from .unroll import FOLDER, normals, slope
from .volumes import WORKERS, Zarr

Image.MAX_IMAGE_PIXELS = None  # they are large, and our own
PIXEL = 9.4  # um; the public ink detectors for whole scrolls are made for this
LAYERS = 17
SIDE, OVER = 640, 128  # pixels: edge of the blocks that are worked on, and what two of them share
TOGETHER = 1e9  # pixels of the windings drawn at the same time, and bytes of their points
ROWS, AHEAD = 4, 2  # rows of blocks in which they are drawn; blocks fetched ahead
STRIP = 1.5e8  # pixels of a strip of several windings; a larger one is made smaller
BLANK = {"papyrus": 0}  # where there is nothing; the others are white there
PAGE = (244, 226, 190), (150, 118, 78), (28, 22, 18)  # colours of bright and dark papyrus, and of ink
LIT, MIDDLE, FAINT, FULL, DARKEST = 16, 0.62, 0.85, 0.15, 0.88  # its light: coarseness, mean; ink: from and to, cover
COARSER, GAP, SHAPE = 3, 8, 1.5  # overview: most halvings of the scan, pixels between windings, width over height
PART, MANY = 1024, 4000  # rows that are coloured at once; rows and columns that tell how bright a picture is
REACH = 4  # voxels from a surface within which the ink of a 3D map belongs to it
Strip = namedtuple("Strip", "number there at start end")  # a winding, its place, and where and how far its ends move
SEAM = 0.1  # the last columns of a winding that lie on the next one as well are among this share of them
SAME = 3.0  # voxels that two surfaces of one and the same sheet lie apart at most
TURN, LEAST = (40, 0.2), 0.6  # once around is as far as one winding earlier, give or take so many points or this share
TORN = 1.3  # a hole is not bridged if its two sides lie so many times as far apart as they should
STEADY, FADE = 8.0, 40  # joining windings: rows over which the way along is smoothed, pixels in which one fades out


def pictures(
    scroll, folder, z_range=None, windings=None, detectors=None, ink_map=None, pixel=PIXEL, newest=False, streams=1
):
    """Yields the number of every unrolled winding, and pictures of it by name.

    "papyrus" is the brightness of the scan on the surface. The others are made by detectors: by
    name, functions from a stack of layers, the outermost first, to a picture from 0 to 1.
    newest: they are shown the team's newest reconstruction of the scan, and so is "papyrus"
    streams: at how many blocks of a winding they look at the same time

    Without detectors there is a choice of
    ink_map: a published 3D map of the ink, a zarr with several resolutions. The strongest ink near the surface is "ink"
    pixel: um. A coarser resolution of the scan and of the map is read for larger ones
    """
    size, sense = pixel / scroll.facts["voxel_size_um"], facts(folder)["spiral_outward_sense"]
    coarser = min(max(int(np.log2(pixel / PIXEL)), 0), COARSER)
    chunks, moved = view.newest(scroll) if newest else (Chunks(view.scan(scroll, coarser), 2**coarser), None)
    ink = ink_map and mapped(scroll, ink_map, pixel)

    def drawn(group):
        if detectors:
            return _together(group, chunks, size, scroll.axis, sense, detectors, moved, streams)
        return _plain(group, chunks, ink, sense)

    group, total = [], 0
    for (number, _), (points, step) in ahead(lambda found: between(found[1], z_range), places(folder, windings), 4):
        if min(points.shape[:2]) < 3:
            continue
        shape = tuple(int((n - 1) * step / size) + 1 for n in points.shape[:2])
        load = np.prod(shape) + points.nbytes
        total += load
        if group and total > TOGETHER:
            yield from drawn(group)
            group, total = [], load
        group.append((number, points, step / size, shape))
    yield from drawn(group)


def mapped(scroll, root, pixel):
    """The coarsest resolution of a 3D ink map whose voxels are no larger than the pixels, or the finest one."""
    tall, found = view.scan(scroll).shape[0], None
    for level in count():
        try:
            array = Zarr(f"{view.address(root)}/{level}")
        except FileNotFoundError:
            if found is None:
                raise
            return found
        scale = 2.0 ** round(np.log2(tall / array.shape[0]))
        if found is None or scale * scroll.facts["voxel_size_um"] < 1.1 * pixel:
            found = Chunks(array, scale)


def _together(group, chunks, pixel, axis, sense, detectors, moved=None, streams=1):
    """Pictures of windings that lie side by side in the scroll, so that each part of the scan is fetched once.

    group: for every winding its number, points, pixels from one point to the next, and height and width in pixels
    moved: where points of the windings are in the scan behind `chunks`, if they are not in the same place there
    """
    offsets = np.arange(LAYERS // 2, -LAYERS // 2, -1) * pixel
    detectors = dict(papyrus=lambda layers: layers[len(layers) // 2].astype(np.float32), **detectors)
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
        return sample(moved(fine) if moved else fine, normals(fine, sense), chunks, offsets)

    def look(found):
        return {name: detector(found[1]) for name, detector in detectors.items()}

    for ((*_, number, at, _, _), _), seen in ahead(look, ahead(layers, blocks), streams):
        rows, columns = (_fade(s, n) for s, n in zip(at, pages[number]["papyrus"].shape))
        for name, picture in seen.items():
            pages[number][name][at] += (picture - blank[name]) * rows[:, None] * columns
    for number, drawn in pages.items():
        yield number, {name: upright(page.astype(np.float32), sense) for name, page in drawn.items()}


def _plain(group, chunks, ink, sense):
    """The same from the scan alone, and from a map of the ink."""
    papyrus = _strongest(group, chunks, np.zeros(1), sense)
    near = ink and _strongest(group, ink, np.linspace(-REACH, REACH, 5), sense)
    for number, *_ in group:
        parts = dict(papyrus=papyrus.pop(number).astype(np.float32))
        if ink:
            parts["ink"] = 1 - near.pop(number) / np.float32(255)
        yield number, {name: upright(picture, sense) for name, picture in parts.items()}


def _strongest(group, chunks, offsets, sense):
    """The largest value of a volume at these offsets from the surface, for every pixel of all windings. Its
    chunks are read layer after layer, so that each is fetched once."""
    size, grid = np.multiply(chunks.array.chunks, chunks.scale), chunks.array.grid()
    out, aside = {number: np.zeros(shape, np.uint8) for number, *_, shape in group}, 2 * REACH + 20
    heights = {n: (np.fmin.reduce(points[..., 0], 1), np.fmax.reduce(points[..., 0], 1)) for n, points, *_ in group}

    def load(layer):
        rows, wanted = {}, np.zeros(grid[1:], bool)
        begin, end = layer * size[0] - aside, (layer + 1) * size[0] + aside
        for number, points, _, _ in group:
            near = np.flatnonzero((heights[number][1] >= begin) & (heights[number][0] < end))
            if len(near):
                rows[number] = near[[0, -1]]
                part = points[near[0] : near[-1] + 1]
                part = part[(part[..., 0] >= begin) & (part[..., 0] < end)][:, 1:]
                for by in product((-aside, aside), repeat=2):
                    place = np.clip((part + by) / size[1:], 0, np.subtract(grid[1:], 1)).astype(int)
                    wanted[tuple(place.T)] = True
        wanted = list(zip(*np.nonzero(wanted)))
        slots, data = np.full(grid[1:], -1), np.empty((len(wanted), *chunks.array.chunks), np.uint8)

        def fetch(slot):
            chunk = chunks.array.chunk(layer, *wanted[slot])
            if chunk is not None:
                data[slot], slots[wanted[slot]] = chunk, slot

        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(fetch, range(len(wanted))))
        return rows, slots, data

    with ThreadPoolExecutor(WORKERS // 16) as pool:
        for layer, (rows, slots, data) in ahead(load, range(grid[0]), 1):

            def draw(winding):
                number, points, step, shape = winding
                if number in rows:
                    first, last = rows[number]
                    lines = np.arange(max(int(first * step) - 2, 0), min(int((last + 1) * step) + 1, shape[0]))
                    fine = finer(points, step, lines)
                    place = out[number][lines[0] : lines[-1] + 1]
                    strongest(fine, normals(fine, sense), offsets, chunks.scale, layer, slots, data, place)

            list(pool.map(draw, group))
    return out


def _fade(part, whole):
    """Weights of a block along one edge: where two of them overlap the one fades into the other."""
    weight, share = np.ones(part.stop - part.start, np.float32), np.linspace(0, 1, OVER, dtype=np.float32)
    if part.start > 0:
        weight[:OVER] = share
    if part.stop < whole:
        weight[-OVER:] = 1 - share
    return weight


def ahead(work, items, most=AHEAD):
    """Every item and what `work` makes of it. The next ones are worked on while one is in use."""
    with ThreadPoolExecutor(most) as pool:
        waiting = deque()
        for item in items:
            waiting.append((item, pool.submit(work, item)))
            if len(waiting) > most:
                item, ready = waiting.popleft()
                yield item, ready.result()
        for item, ready in waiting:
            yield item, ready.result()


def smaller(scroll, folder, z_range=None, windings=None, pixel=PIXEL):
    """How many times smaller a strip of these windings has to be than they are, to be no larger than STRIP."""
    surfaces = (between(place, z_range) for _, place in places(folder, windings))
    voxels = sum(points.shape[0] * points.shape[1] * step**2 for points, step in surfaces)
    return max(int(np.ceil((voxels / STRIP) ** 0.5 * scroll.facts["voxel_size_um"] / pixel)), 1)


def joined(scroll, folder, drawn, z_range=None, pixel=PIXEL):
    """Pictures of consecutive windings as one strip, because a line of text runs on from one to the next.

    drawn: by its number for every winding what `pictures` gave. They are taken out one by one, for the sake of memory
    The last columns of a winding lie on the same papyrus as the first ones of the next. There both are moved
    until they meet, less and less towards the middle of either winding, and the one picture fades into the other.
    """
    sense, parts, usual, last = facts(folder)["spiral_outward_sense"], [], None, None
    for number, place in places(folder):
        if number in drawn:
            points, step = between(place, z_range)
            there = np.isfinite(points[..., 0])
            rows, wide = len(points), points.shape[1] / (1 + OVERLAP)
            at, start = np.array([lowest_row(points, step), 0.0]), np.zeros((rows, 3))
            if parts:
                before = parts[-1]
                if found := seam(last, points, step, usual):
                    inner, outer = found
                    way = np.median(inner - outer, 0)
                    usual, aside = way[1], (inner - outer - way) / 2
                    first = there.argmax(1)[outer[:, 0].astype(int)]
                    start = by_row(outer[:, 0], np.column_stack([first, aside]), rows)
                    end = np.column_stack([first + inner[:, 1] - outer[:, 1], -aside])
                    parts[-1] = before._replace(end=by_row(inner[:, 0], end, len(last)))
                else:
                    way = at[0] - lowest_row(last, step), last.shape[1]
                at = before.at + way
            parts.append(Strip(number, there, at, start, start * [1, 0, 0] + [wide, 0, 0]))
            last = points
    size = step * scroll.facts["voxel_size_um"] / pixel  # pixels from one point to the next
    names, reaches = list(drawn[parts[0].number]), [reach(part) for part in parts]
    low, high = np.min([first for first, _ in reaches], 0), np.max([end for _, end in reaches], 0)
    height, wide = np.ceil((high - low) * size).astype(int)
    # the last one tells how much light falls on a place; half a number is exact enough, and saves memory
    *strips, total = np.zeros((len(names) + 1, height, wide), np.float16)
    for part, (corner, _) in zip(parts, reaches):
        there, grid = part.there, moved(part)
        ends = np.stack([there.argmax(1), there.shape[1] - 1 - there[:, ::-1].argmax(1)], 1)
        square = np.pad(there[:-1, :-1] & there[1:, :-1] & there[:-1, 1:] & there[1:, 1:], ((0, 1), (0, 1)))
        begin, stop = np.ceil((corner - low) * size), np.floor((corner - low + grid.shape[1:] - 1) * size) + 1
        rows, columns = (slice(int(a), int(b)) for a, b in zip(begin, stop))
        raw = [upright(picture, sense).astype(np.float32) for picture in drawn.pop(part.number).values()]
        for picture, strip in zip([*raw, np.ones_like(raw[0])], [*strips, total]):
            place = strip[rows, columns]
            place += _laid(picture, square, ends, grid, begin / size - (corner - low), size, *place.shape)
    rows, columns = (slice(n[0], n[-1] + 1) for n in (np.flatnonzero((total > 0).any(axis)) for axis in (1, 0)))
    for name, strip in zip(names, strips):  # in place, for the sake of memory
        np.divide(strip, total, out=strip, where=total > 0)
        strip[total == 0] = BLANK.get(name, 1)
    return {name: upright(strip[rows, columns], sense) for name, strip in zip(names, strips)}


def seam(inner, outer, step, usual=None):
    """Places where the end of a winding and the beginning of the next one lie on the same papyrus: for each its row
    and column in the one, and in the other. None if they meet nowhere.

    usual: how many columns lay between the two one winding earlier, where that is known
    """
    width, there, also = max(int(SEAM * inner.shape[1]), 3), *(np.isfinite(p[..., 0]) for p in (inner, outer))
    first, last = there.argmax(1), inner.shape[1] - there[:, ::-1].argmax(1)
    usual = usual or np.where(there.any(1), last - first, 0).max(initial=0)
    a = np.argwhere(there & (np.arange(inner.shape[1]) >= last[:, None] - width))
    b = np.argwhere(also & (np.arange(outer.shape[1]) < also.argmax(1)[:, None] + width))
    if not len(a) or not len(b):
        return None
    away, nearest = cKDTree(outer[tuple(b.T)]).query(inner[tuple(a.T)], distance_upper_bound=step)
    a, b = a[np.isfinite(away)], b[nearest[np.isfinite(away)]]
    toward, on = outer[tuple(b.T)] - inner[tuple(a.T)], a.astype(float)
    for axis in (0, 1):  # the nearest point lies beside the place, so far on the grid of the inner winding
        way = slope(inner, axis)[tuple(a.T)]
        beside = (toward * way).sum(-1) / (way**2).sum(-1)
        toward, on[:, axis] = toward - beside[:, None] * way, on[:, axis] + beside
    far = on[:, 1] - b[:, 1]  # where that is near 0 instead, one winding lies on the other
    around = (far > LEAST * usual) & (np.abs(far - usual) < max(TURN[0], TURN[1] * usual))
    met = (np.linalg.norm(toward, axis=-1) < SAME) & around
    return (on[met], b[met].astype(float)) if met.any() else None


def by_row(row, values, count):
    """The medians of values for each of `count` rows, smoothed. Rows without any are filled from the others."""
    order, row = np.argsort(row, kind="stable"), np.round(row)
    known, begin = np.unique(row[order], return_index=True)
    lines = np.transpose([np.median(part, 0) for part in np.split(values[order], begin[1:])])
    lines = np.stack([np.interp(np.arange(count), known, line) for line in lines], 1)
    return gaussian_filter1d(lines, STEADY, axis=0, mode="nearest")


def reach(part):
    """From where to where on the strip a winding is laid, rows and columns."""
    by = np.stack([0 * part.start[:, 1:], part.start[:, 1:], part.end[:, 1:]])
    return part.at + np.floor(by.min((0, 1))), part.at + np.ceil(by.max((0, 1))) + part.there.shape


def moved(part):
    """What comes to lie where a winding is laid: its row and column for every point of a grid there, see `reach`."""
    column, (first, *begin), (last, *end) = np.arange(part.there.shape[1]), *(e.T[..., None] for e in part[-2:])
    middle, both = (first + last) / 2, OVERLAP * (last - first)  # columns that lie on the winding before as well
    inward = np.clip((middle - column) / np.maximum(middle - first - both, 1), 0, 1)
    outward = np.clip((column - middle) / np.maximum(last - middle, 1), 0, 1)
    by = np.stack([inward * a + outward * b for a, b in zip(begin, end)])
    low, high = (place - part.at for place in reach(part))
    grid = np.indices((high - low).astype(int)) + low[:, None, None]
    source = grid
    for _ in range(3):  # how far a place has been moved is known by its old row and column
        source = grid - np.stack([map_coordinates(line, source, order=1, mode="nearest") for line in by])
    return source


@nb.njit(parallel=True, cache=True)
def _laid(picture, square, ends, grid, offset, size, height, width):
    """A part of a strip with nothing but the picture of one winding on it, with less weight near both of its ends.

    square: whether there is papyrus between a point and the next ones; ends: the first and last column of every row
    grid: see `moved`; offset: where on it the first pixel of the part lies; size: pixels from one point to the next
    """
    strip = np.zeros((height, width), np.float32)
    for i in nb.prange(height):
        r = min(int(i / size + offset[0]), grid.shape[1] - 2)
        v = i / size + offset[0] - r
        for j in range(strip.shape[1]):
            c = min(int(j / size + offset[1]), grid.shape[2] - 2)
            w = j / size + offset[1] - c
            row, column = (1 - v) * ((1 - w) * grid[:, r, c] + w * grid[:, r, c + 1]) + v * (
                (1 - w) * grid[:, r + 1, c] + w * grid[:, r + 1, c + 1]
            )
            if not (0 <= row < len(ends) and 0 <= column):
                continue
            aside = min(column - ends[int(row), 0], ends[int(row), 1] - column) * size / FADE
            light, y, x = min(max(aside, 1e-3), 1), row * size, column * size
            for p in range(int(y), min(int(y) + 2, picture.shape[0])):
                for q in range(int(x), min(int(x) + 2, picture.shape[1])):
                    if square[int(p / size), int(q / size)]:
                        strip[i, j] += light * (1 - abs(y - p)) * (1 - abs(x - q)) * picture[p, q]
    return strip


def overview(scroll, folder, windings=None, join=False, files=None, ink_map=None, pixel=None):
    """The whole papyrus as it lay before it was rolled: all unrolled windings side by side, or joined to one
    sheet, broken into lines that are read from the left to the right.

    files: more pictures to show like that, by name a function from the number of a winding to its file
    ink_map: see `pictures`
    pixel: um, by default one for every point of the surfaces
    """
    sense, low = facts(folder)["spiral_outward_sense"], {}
    for number, place in places(folder, windings):
        points, step = read_surface(place)
        low[number], step = lowest_row(points, step), step * scroll.facts["voxel_size_um"]
    pixel, drawn = pixel or step, {}
    for number, parts in pictures(scroll, folder, None, windings, None, ink_map, pixel):
        others = {name: opened(file(number), parts["papyrus"].shape) for name, file in (files or {}).items()}
        drawn[number] = {name: picture.astype(np.float16) for name, picture in (parts | others).items()}
    names = list(next(iter(drawn.values())))
    if join:
        sheets = joined(scroll, folder, drawn, pixel=pixel)
    else:
        begin = min(low[n] for n in drawn)
        above = {n: round((low[n] - begin) * step / pixel) for n in drawn}
        end = max(above[n] + len(parts["papyrus"]) for n, parts in drawn.items())
        wide, left = sum(parts["papyrus"].shape[1] + GAP for parts in drawn.values()), 0
        sheets = {name: np.full((end, wide), BLANK.get(name, 1), np.float16) for name in names}
        for n in list(drawn):
            for name, picture in drawn.pop(n).items():
                picture, sheet = upright(picture, sense), sheets[name]
                place = slice(above[n], above[n] + len(picture)), slice(left, left + picture.shape[1])
                sheet[place] = picture
            left = place[1].stop + GAP
        sheets = {name: upright(sheet, sense) for name, sheet in sheets.items()}
    return {name: folded(sheets.pop(name), BLANK.get(name, 1)) for name in names}, pixel


def folded(sheet, blank):
    """A long sheet broken into lines, about as wide as high."""
    height, width = sheet.shape
    lines = max(round((width / (height + GAP) / SHAPE) ** 0.5), 1)
    if lines == 1:
        return sheet
    wide = -(-width // lines)
    out = np.full((lines * (height + GAP), wide), blank, sheet.dtype)
    for k in range(lines):
        part = sheet[:, k * wide : (k + 1) * wide]
        out[k * (height + GAP) :][:height, : part.shape[1]] = part
    return out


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


def page(papyrus, ink, by=2):
    """Both in one picture, `by` times smaller, the way a photograph would show them: dark ink on evenly lit papyrus."""
    height, width = (n // by for n in papyrus.shape)
    few, scale = papyrus[: height * by : LIT * by, : width * by : LIT * by], brightness(papyrus)
    share = gaussian_filter((few > 0).astype(np.float32), 8)
    light = gaussian_filter(stretched(few, scale), 8) / np.maximum(share, 0.01)  # how bright it is around every place
    drawn = np.full((height, width, 3), 255, np.uint8)
    for top in range(0, height, PART):
        end = min(top + PART, height)
        raw, dark = papyrus[top * by : end * by], shrunk(ink[top * by : end * by], by)
        there = shrunk(raw > 0, by)  # where a pixel is not full of papyrus it counts for less
        around = Image.fromarray(light).resize(
            (width, end - top), Image.Resampling.BILINEAR, (0, top / LIT, width / LIT, end / LIT)
        )
        even = np.clip(MIDDLE + shrunk(stretched(raw, scale), by) / np.maximum(there, 0.01) - np.asarray(around), 0, 1)
        cover = DARKEST * np.clip((FAINT - dark) / (FAINT - FULL), 0, 1)
        for k, (bright, dim, black) in enumerate(zip(*PAGE)):
            colour = dim + (bright - dim) * even
            drawn[top:end, :, k][there > 0.5] = (colour + (black - colour) * cover)[there > 0.5]
    return drawn


def shrunk(picture, by):
    """The mean of every square of so many pixels. What is left over at the end is cut off."""
    height, width = (n // by for n in picture.shape)
    return picture[: height * by, : width * by].reshape(height, by, width, by).mean((1, 3), dtype=np.float32)


def save(picture, file, pixel=PIXEL, stretch=False):
    """A picture with values from 0 to 1, or one in colours, with its true size. stretch: it is brightness instead."""
    dots, scale = 25400 / pixel, brightness(picture) if stretch else (0, 1)
    if picture.ndim == 2:
        parts = (picture[top : top + PART] for top in range(0, len(picture), PART))
        picture = np.concatenate([(stretched(part, scale) * 255).astype(np.uint8) for part in parts])
    Image.fromarray(picture).save(file, dpi=(dots, dots), quality=88)


def stretched(papyrus, scale):
    """Brightness from 0 to 1 on this scale, see `brightness`."""
    return np.clip((papyrus - np.float32(scale[0])) / np.float32(scale[1]), 0, 1)


def brightness(papyrus):
    """The darkest place that counts, and how much brighter the brightest is, without the outermost hundredths."""
    few = papyrus[tuple(slice(None, None, max(n // MANY, 1)) for n in papyrus.shape)]
    low, high = np.percentile(few[few > 0], (1, 99.5)) if few.any() else (0, 1)
    return low, max(high - low, 1)
