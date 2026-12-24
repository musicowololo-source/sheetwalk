"""Pictures of the unrolled windings the way one reads them: the papyrus, and the ink on it.

The writing is on the side that faces the axis, and a text begins at the outer end of its
scroll. So from left to right a line runs inward, against the columns of a winding, and the
sense of the spiral tells which end of the scroll is its top.
"""

import re
from collections import namedtuple
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from . import view
from .contour import OVERLAP
from .inputs import facts, read_surface
from .layers import Chunks, finer, sample
from .unroll import FOLDER, normals

PIXEL = 9.4  # um; the public ink detectors for whole scrolls are made for this
LAYERS = 17
ROWS, OVER = 1024, 128  # pixels: height of the strips that are worked on, and what two of them share
COARSER, GAP, SHAPE = 3, 8, 1.5  # overview: halvings of the scan, pixels between windings, width over height
Strip = namedtuple("Strip", "number points low at start end")  # a winding, and where and how far its ends are moved
SEAM = 0.1  # the last columns of a winding that lie on the next one as well are among this share of them
SAME = 3.0  # voxels that two surfaces of one and the same sheet lie apart at most
TURN, LEAST = (40, 0.2), 0.6  # once around is as far as one winding earlier, give or take so many points or this share
STEADY, FADE = 8.0, 40  # joining windings: rows over which the way along is smoothed, pixels in which one fades out


def pictures(scroll, folder, z_range=None, windings=None, detectors=None):
    """Yields the number of every unrolled winding, and pictures of it by name.

    "papyrus" is the brightness of the scan on the surface. The others are made by detectors: by
    name, functions from a stack of layers, the outermost first, to a picture from 0 to 1.
    """
    detectors = dict(papyrus=lambda layers: layers[LAYERS // 2].astype(np.float32), **(detectors or {}))
    chunks, pixel = Chunks(view.scan(scroll)), PIXEL / scroll.facts["voxel_size_um"]
    sense = facts(folder)["spiral_outward_sense"]
    offsets = np.arange(LAYERS // 2, -LAYERS // 2, -1) * pixel
    for number, place in places(folder, windings):
        points, step = between(place, z_range)
        if min(points.shape[:2]) < 3:
            continue
        height = int((len(points) - 1) * step / pixel) + 1
        strips = {name: [] for name in detectors}
        for top in range(0, max(height - OVER, 1), ROWS - OVER):
            fine = finer(points, step / pixel, np.arange(top, min(top + ROWS, height)))
            layers = sample(fine, normals(fine, sense), chunks, offsets)
            for name, detector in detectors.items():
                _append(strips[name], detector(layers))
        yield number, {name: upright(np.concatenate(parts), sense) for name, parts in strips.items()}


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
    blank = {"papyrus": 0}
    return {
        name: upright(np.where(total > 0, strip / np.maximum(total, 1e-9), blank.get(name, 1)), sense)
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


def overview(scroll, folder, windings=None, join=False):
    """The whole papyrus as it lay before it was rolled: all unrolled windings side by side, or joined to one
    sheet. One pixel for every point of the surfaces, broken into lines that are read from the left to the right."""
    chunks, sense, drawn = Chunks(view.scan(scroll, COARSER)), facts(folder)["spiral_outward_sense"], {}
    for number, place in places(folder, windings):
        points, step = read_surface(place)
        at = (points + 0.5) / 2**COARSER - 0.5
        drawn[number] = lowest_row(points, step), sample(at, np.zeros_like(at), chunks, [0])[0]
    pixel = step * scroll.facts["voxel_size_um"]
    if join:
        drawn = {number: dict(papyrus=upright(part, sense)) for number, (_, part) in drawn.items()}
        sheet = joined(scroll, folder, drawn, pixel=pixel)["papyrus"]
    else:
        low, high = min(first for first, _ in drawn.values()), max(first + len(part) for first, part in drawn.values())
        pages = [np.pad(part, ((first - low, high - first - len(part)), (0, GAP))) for first, part in drawn.values()]
        sheet = upright(np.concatenate(pages, 1), sense)
    height, width = sheet.shape
    if (lines := round((width / (height + GAP) / SHAPE) ** 0.5)) > 1:
        sheet = np.pad(sheet, ((0, GAP), (0, -width % lines)))
        sheet = np.concatenate(np.split(sheet, lines, 1))
    return sheet, pixel


def between(place, z_range):
    """The rows of a surface that reach into this range of slices, and the voxels between its points."""
    points, step = read_surface(place)
    if z_range:
        z = points[..., 0]
        points = points[((z >= z_range[0]) & (z < z_range[1])).any(1)]
    return points, step


def lowest_row(points, step):
    """The height of the first row of a surface, in rows."""
    return int(np.round(np.nanmedian(points[..., 0] / step - np.arange(len(points))[:, None])))


def places(folder, windings=None):
    """Numbers and folders of the unrolled windings, all or from the first to the last one given."""
    found = [(int(re.sub(r"\D", "", place.name)), place) for place in (Path(folder) / FOLDER).glob("w[0-9]*")]
    return sorted((n, place) for n, place in found if not windings or windings[0] <= n <= windings[1])


def _append(strips, strip):
    """The next strip of a picture: where two of them overlap the one fades into the other."""
    if strips:
        share = np.linspace(0, 1, OVER, dtype=np.float32)[:, None]
        strip[:OVER] = (1 - share) * strips[-1][-OVER:] + share * strip[:OVER]
        strips[-1] = strips[-1][:-OVER]
    strips.append(strip)


def upright(picture, sense):
    """From rows along z and columns outward to the way it is read."""
    return picture[::-1, ::-1] if sense == "CW" else picture[:, ::-1]


def save(picture, file, pixel=PIXEL):
    """A picture with values from 0 to 1, with its true size."""
    dots = 25400 / pixel
    Image.fromarray((np.clip(picture, 0, 1) * 255).astype(np.uint8)).save(file, dpi=(dots, dots))


def stretched(papyrus):
    """Brightness from 0 to 1, without the outermost hundredths."""
    low, high = np.percentile(papyrus[papyrus > 0], (1, 99.5)) if papyrus.any() else (0, 1)
    return np.clip((papyrus - low) / max(high - low, 1), 0, 1)
