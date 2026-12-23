"""Pictures of the unrolled windings the way one reads them: the papyrus, and the ink on it.

The writing is on the side that faces the axis, and a text begins at the outer end of its
scroll. So from left to right a line runs inward, against the columns of a winding, and the
sense of the spiral tells which end of the scroll is its top.
"""

import re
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
SEAM = 0.1  # the last columns of a winding that lie on the next one as well are among this share of them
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


def joined(scroll, folder, drawn, z_range=None):
    """Pictures of consecutive windings as one strip, because a line of text runs on from one to the next.

    drawn: by its number for every winding what `pictures` gave
    The last columns of a winding lie on the same papyrus as the first ones of the next. There the rows
    are moved along until the two meet, less and less over the first half of the winding, and the one
    picture fades into the other.
    """
    sense, parts = facts(folder)["spiral_outward_sense"], []
    for number, place in places(folder):
        if number in drawn:
            points, step = between(place, z_range)
            low, start = lowest_row(points, step), np.zeros(len(points))
            if parts:
                start = parts[-1][4] + seam(*parts[-1][1:3], points, low, step)
            parts.append((number, points, low, start, np.median(start)))
    size = step * scroll.facts["voxel_size_um"] / PIXEL  # pixels from one point to the next
    names, lowest, left = list(drawn[parts[0][0]]), min(p[2] for p in parts), min(p[3].min() for p in parts)
    shapes = [drawn[number][names[0]].shape for number, *_ in parts]
    height = max(round((low - lowest) * size) + tall for (_, _, low, _, _), (tall, _) in zip(parts, shapes))
    wide = max(int((max(start.max(), at) - left) * size) + w + 1 for (_, _, _, start, at), (_, w) in zip(parts, shapes))
    strips, total = np.zeros((len(names), height, wide), np.float32), np.zeros((height, wide), np.float32)
    for (number, points, low, start, at), (tall, width) in zip(parts, shapes):
        raw = [upright(drawn[number][name], sense) for name in names]
        there, x = np.isfinite(points[..., 0]), (np.arange(width) + 0.5) / size
        column, near = np.minimum(x.astype(int), there.shape[1] - 1), np.maximum(1 - 2 * x / there.shape[1], 0)
        top = round((low - lowest) * size)
        for i, row in enumerate(np.minimum(np.arange(tall) / size, len(there) - 1)):
            seen = there[int(row)][column]
            if not seen.any():
                continue
            ends = x[seen][[0, -1]]
            weight = seen * np.clip(np.minimum(x - ends[0], ends[1] - x) * size / FADE, 1e-3, 1)
            place = (x + at - left + (np.interp(row, np.arange(len(start)), start) - at) * near) * size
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


def seam(inner, before, outer, low, step):
    """For every row of a winding, how many columns after the first one of the winding before it begins.

    before, low: heights of the first rows of the two, in rows
    """
    begin, width = max(low, before), max(int(SEAM * inner.shape[1]), 3)
    rows = min(before + len(inner), low + len(outer)) - begin
    a, b = inner[begin - before :][:rows, -width:], outer[begin - low :][:rows, :width]
    away = np.linalg.norm(a[:, :, None] - b[:, None], axis=-1)
    away[np.isnan(away)] = np.inf
    nearest = away.argmin(2)
    ahead = np.gradient(a, axis=1)
    beside = ((np.take_along_axis(b, nearest[..., None], 1) - a) * ahead).sum(-1) / (ahead**2).sum(-1)
    found = np.where(away.min(2) < step, inner.shape[1] - width + np.arange(width) + beside - nearest, np.nan)
    seen = np.isfinite(found).any(1)
    if not seen.any():
        return np.full(len(outer), inner.shape[1] / (1 + OVERLAP))
    way = np.interp(np.arange(len(outer)), np.flatnonzero(seen) + begin - low, np.nanmedian(found[seen], 1))
    return gaussian_filter1d(way, STEADY, mode="nearest")


def overview(scroll, folder, windings=None):
    """The whole papyrus as it lay before it was rolled: all unrolled windings side by side, one pixel for
    every point of the surfaces, broken into lines that are read from the left to the right."""
    chunks, parts = Chunks(view.scan(scroll, COARSER)), []
    for number, place in places(folder, windings):
        points, step = read_surface(place)
        first = lowest_row(points, step)
        at = (points + 0.5) / 2**COARSER - 0.5
        parts.append((first, sample(at, np.zeros_like(at), chunks, [0])[0]))
    low, high = min(first for first, _ in parts), max(first + len(part) for first, part in parts)
    pages = [np.pad(part, ((first - low, high - first - len(part)), (0, GAP))) for first, part in parts]
    sheet = upright(np.concatenate(pages, 1), facts(folder)["spiral_outward_sense"])
    height, width = sheet.shape
    if (lines := round((width / (height + GAP) / SHAPE) ** 0.5)) > 1:
        sheet = np.pad(sheet, ((0, GAP), (0, -width % lines)))
        sheet = np.concatenate(np.split(sheet, lines, 1))
    return sheet, step * scroll.facts["voxel_size_um"]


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
