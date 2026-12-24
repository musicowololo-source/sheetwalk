"""The sure parts of all windings, for villa's spiral fit.

What that fit follows best are patches: pieces of single sheets that people have traced and checked.
Here they are cut out of the unrolled windings, wherever the confidence is high all over a piece.
Points on each piece say which winding it is on:

patches/w040_z15000_01/   a connected piece of winding 40 (tifxyz)
abs_winding.json          points on the pieces with the number of their winding, counted from the axis
"""

import shutil
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import find_objects, label

from . import reading, rows
from .inputs import facts, read_surface, write_surface
from .numbering import angles

FOLDER, NUMBERS = "patches", "abs_winding.json"  # under this name the numbers count as absolute
SURE = 80  # percent
EVERY = 2  # of the points of a winding one is taken
HIGH = 1000.0  # voxels along the scroll in one piece
SMALLEST = 60  # squares of the grid in a piece
APART = 30  # steps of the grid from one numbered point to the next
SEAM = 0.1  # turns from the beginning and the end of a winding without numbers: a fit may put the seam elsewhere


def pieces(sure):
    """Connected pieces of a grid whose points are all sure: rows and columns of each, and its points there."""
    square = sure[:-1, :-1] & sure[1:, :-1] & sure[:-1, 1:] & sure[1:, 1:]
    if not square.any():
        return
    marks, _ = label(square, np.ones((3, 3)))
    for mark, (r, c) in enumerate(find_objects(marks), 1):
        inside = marks[r, c] == mark
        if inside.sum() >= SMALLEST:
            points = np.pad(inside, ((0, 1), (0, 1)))
            points[1:] |= points[:-1]
            points[:, 1:] |= points[:, :-1]
            yield slice(r.start, r.stop + 1), slice(c.start, c.stop + 1), points


def write(scroll, folder, z_range=None, sure=SURE, log=print):
    """Cut the unrolled windings in `folder` into sure pieces and write them with their numbers."""
    folder = Path(folder)
    shutil.rmtree(folder / FOLDER, ignore_errors=True)
    sense, numbered, count, kept, total = facts(folder)["spiral_outward_sense"], [], 0, 0, 0
    area, voxel = 0, scroll.facts.get("voxel_size_um")
    for number, place in reading.places(folder):
        points, step = read_surface(place)
        points, step = points[::EVERY, ::EVERY], step * EVERY
        level = tifffile.imread(place / "confidence.tif")[::EVERY, ::EVERY]
        z = points[..., 0]
        there = np.isfinite(z) & ((z >= z_range[0]) & (z < z_range[1]) if z_range else True)
        total += there.sum()
        high = max(int(HIGH / step), 2)
        for top in range(0, len(points) - 1, high):
            part, on = points[top : top + high + 1], []
            for n, (r, c, mine) in enumerate(pieces((there & (level >= sure))[top : top + high + 1])):
                piece = np.where(mine[..., None], part[r, c], np.nan)
                name = f"w{number:03d}_z{np.nanmin(piece[..., 0]):05.0f}_{n:02d}"
                area += write_surface(folder / FOLDER / name, piece, f"{scroll.name}_{name}", step, voxel, about=WHOLE)
                on.append(some(piece[mine], np.argwhere(mine), scroll.axis, sense))
                count, kept = count + 1, kept + mine.sum()
            if sum(map(len, on)):
                on = np.concatenate(on)
                numbered.append((f"winding {number}, z {on[:, 0].min():.0f}", on, np.full(len(on), number)))
    _, clicked = rows.write(numbered, folder / NUMBERS, absolute=True)
    log(f"{count} pieces with {kept / max(total, 1):.0%} of all points, {area:.0f} cm2; {clicked} points are numbered")
    return count


WHOLE = dict(spiral_patch_erode_cells=0)  # tells the fit that their edges are as good as the rest


def some(points, place, axis, sense):
    """A few points of a piece, far apart and not where a winding begins or ends."""
    turns = angles(points.astype(float), axis, sense) / (2 * np.pi)
    away = np.flatnonzero((turns > SEAM) & (turns < 1 - SEAM))
    block = place[away] // APART
    order = np.lexsort(block.T[::-1])
    _, first, count = np.unique(block[order], axis=0, return_index=True, return_counts=True)
    return points[away[order[first + count // 2]]]
