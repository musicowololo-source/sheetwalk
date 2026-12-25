"""Pictures to check a count by eye.

`section` shows a whole cross-section of the scan. The colour of the counted sheets starts
again every six windings, so along a sheet it may only change once around the axis.
`windings` shows the same with the unrolled windings as lines.
`strip` shows the scan from the axis outward in one direction, with the number of every sheet.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from . import store
from .inputs import read_surface
from .layers import Chunks
from .volumes import BUCKET, Shards, Zarr

COLOURS = ((255, 92, 80), (72, 168, 255), (80, 220, 110), (255, 205, 60), (220, 110, 255), (90, 230, 225))
NEAR = 10  # voxels in z from the slice within which crossings are shown


def read_plane(zarr, z, y0, y1, x0, x1):
    """Part of one slice of a volume, 0 where it is empty."""
    _, m, n = zarr.chunks
    out = np.zeros((y1 - y0, x1 - x0), zarr.dtype)
    depth, height, width = zarr.shape
    if not 0 <= z < depth:
        return out
    top, left, bottom, right = max(y0, 0), max(x0, 0), min(y1, height), min(x1, width)

    def paste(place):
        j, k = place
        chunk = zarr.chunk(z // zarr.chunks[0], j, k)
        if chunk is None:
            return
        a, b = max(j * m, top), min((j + 1) * m, bottom)
        c, d = max(k * n, left), min((k + 1) * n, right)
        out[a - y0 : b - y0, c - x0 : d - x0] = chunk[z % zarr.chunks[0], a - j * m : b - j * m, c - k * n : d - k * n]

    places = [(j, k) for j in range(top // m, -(-bottom // m)) for k in range(left // n, -(-right // n))]
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(paste, places))
    return out


def grey(image):
    """Stretch the brightness of the papyrus over the whole range."""
    inside = image[image > 0]
    if not inside.size:
        return image.astype(np.uint8)
    low, high = np.percentile(inside, (1, 99.5))
    return (np.clip((image - low) / max(high - low, 1), 0, 1) * 255).astype(np.uint8)


def scan(scroll, coarser=0):
    """The scan at the resolution of the count, or 2**coarser times coarser."""
    root, level = scroll.facts["ct"].rsplit("/", 1)
    return Zarr(f"{address(root)}/{int(level) + coarser}")


def newest(scroll):
    """The team's newest reconstruction of the same scan, as chunks, and a function that takes points into it: it begins
    some slices earlier or later, and they are closer together."""
    matrix = np.array(scroll.facts["newest"]["matrix_zyx"], np.float32)
    return Chunks(Shards(address(scroll.facts["newest"]["ct"]))), lambda points: points @ matrix[:, :3].T + matrix[:, 3]


def address(root):
    """Of a volume given by its URL, by an absolute path or by its place in the public bucket."""
    return root if "://" in str(root) or Path(root).is_absolute() else f"{BUCKET}/{root}"


def crossings(root, z):
    """Position and winding of the numbered crossings near one slice."""
    rays = store.read(root, (z - 200, z + 200))
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    points = rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray]
    near = (np.abs(points[:, 0] - z) <= NEAR) & (rays["winding"] != np.iinfo(np.int16).min)
    return points[near], rays["winding"][near].astype(int)


def _background(scroll, z, size):
    """The slice at height z in colour, dark enough for others to stand out, at most about `size`
    pixels wide. Also how many times smaller it is, and the box of what is in it."""
    coarser = max(0, int(np.ceil(np.log2(max(scroll.shape[1:]) / size) - 0.2)))
    volume, f = scan(scroll, coarser), 2**coarser
    slice_ = grey(read_plane(volume, z // f, 0, volume.shape[1], 0, volume.shape[2]))
    ys, xs = np.nonzero(slice_)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(ys) else None
    return Image.fromarray(slice_ // 5 * 3).convert("RGB"), f, box


def _numbers(picture, f, centre, points, winding):
    """A cross on the axis, and the number of every tenth winding in four directions from there."""
    draw, font = ImageDraw.Draw(picture), ImageFont.load_default(size=15)
    cy, cx = centre
    draw.line([cx / f - 8, cy / f, cx / f + 8, cy / f], fill="white")
    draw.line([cx / f, cy / f - 8, cx / f, cy / f + 8], fill="white")
    away = points - centre
    for up, right in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        along, aside = away @ [up, right], np.abs(away @ [right, up])
        for number in range(10, winding.max(initial=0) + 1, 10):
            k = (winding == number) & (aside < 60) & (along > 0)
            if k.any():
                r = np.median(along[k])
                at = ((cx + r * right) / f, (cy + r * up) / f)
                draw.text(at, str(number), fill="white", font=font, anchor="mm", stroke_width=2, stroke_fill="black")


def section(scroll, root, z, size=2000):
    """The slice at height z with all crossings near it."""
    picture, f, box = _background(scroll, z, size)
    pixels = np.asarray(picture).copy()
    points, winding = crossings(root, z)
    y, x = (points[:, 1:] / f).astype(int).T
    colour = np.array(COLOURS, np.uint8)[winding % len(COLOURS)]
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        pixels[np.minimum(y + dy, len(pixels) - 1), np.minimum(x + dx, pixels.shape[1] - 1)] = colour
    picture = Image.fromarray(pixels)
    _numbers(picture, f, scroll.axis(np.array([float(z)]))[0], points[:, 1:], winding)
    return picture.crop(box) if box else picture


def outline(points, z):
    """Points y, x in which a surface with rows along the scroll crosses height z, NaN where it does not."""
    low, high = points[:-1], points[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        share = (z - low[..., 0]) / (high[..., 0] - low[..., 0])
        crosses = (share >= 0) & (share < 1)
    row, column = crosses.argmax(0), np.arange(points.shape[1])
    line = low[row, column] + share[row, column, None] * (high - low)[row, column]
    line[~crosses.any(0)] = np.nan
    return line[:, 1:]


def windings(scroll, folder, z, size=2000):
    """The slice at height z with the unrolled windings of `folder` as lines."""
    picture, f, box = _background(scroll, z, size)
    draw, points, number = ImageDraw.Draw(picture), [], []
    for place in sorted(folder.glob("w[0-9]*")):
        line = outline(read_surface(place)[0], z)
        there = np.isfinite(line[:, 0])
        winding = int(place.name[1:])
        points.append(line[there])
        number.append(np.full(there.sum(), winding))
        for a, b in zip(line[:-1][there[1:] & there[:-1]] / f, line[1:][there[1:] & there[:-1]] / f):
            draw.line([a[1], a[0], b[1], b[0]], fill=COLOURS[winding % len(COLOURS)], width=1 if f > 2 else 2)
    if points:
        centre = scroll.axis(np.array([float(z)]))[0]
        _numbers(picture, f, centre, np.concatenate(points), np.concatenate(number))
    return picture.crop(box) if box else picture


def strip(scroll, root, z, degrees, half=36, zoom=3, wide=1800):
    """The scan from the axis outward, `degrees` from the x axis towards y, line by line."""
    points, winding = crossings(root, z)
    centre = scroll.axis(np.array([float(z)]))[0]
    out = np.array([np.sin(np.radians(degrees)), np.cos(np.radians(degrees))])
    aside = np.array([out[1], -out[0]])
    along, off = (points[:, 1:] - centre) @ out, (points[:, 1:] - centre) @ aside
    shown = (along > 0) & (np.abs(off) < half)
    along, off, winding = along[shown], off[shown], winding[shown]
    rows = max(1, int(np.ceil((along.max(initial=0) + 30) * zoom / wide)))
    font, high, title = ImageFont.load_default(size=12), 2 * half * zoom, 16
    picture = Image.new("RGB", (wide, rows * (high + title + 6)), "white")
    volume = scan(scroll)
    for row in range(rows):
        r = (row * wide + np.arange(wide)) / zoom
        w = np.arange(high) / zoom - half
        y, x = (centre[i] + r[None] * out[i] + w[:, None] * aside[i] for i in (0, 1))
        y0, x0 = int(y.min()) - 1, int(x.min()) - 1
        plane = read_plane(volume, z, y0, int(y.max()) + 3, x0, int(x.max()) + 3)
        line = Image.fromarray(grey(map_coordinates(plane.astype(np.float32), [y - y0, x - x0], order=1))).convert(
            "RGB"
        )
        draw, top = ImageDraw.Draw(line), row * (high + title + 6)
        names = ImageDraw.Draw(picture)
        here = (along >= r[0]) & (along < r[-1])
        for a, b, n in zip(along[here], off[here], winding[here]):
            u, v = (a - r[0]) * zoom, (b + half) * zoom
            draw.ellipse([u - 3, v - 3, u + 3, v + 3], outline=COLOURS[n % len(COLOURS)], width=2)
        picture.paste(line, (0, top + title))
        last = -99
        for n in np.unique(winding[here]):
            u = (np.median(along[here & (winding == n)]) - r[0]) * zoom
            if u - last > 21:  # numbers must not run into each other
                names.text((u, top + title / 2), str(n), fill="black", font=font, anchor="mm")
                last = u
    return picture
