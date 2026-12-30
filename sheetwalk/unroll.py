"""Unrolled windings: surfaces that each follow one sheet once around the scroll.

In every slice a winding is traced along the winding field, from the half plane where windings
begin until it has come around. The rows are laid side by side as they were on the flat sheet.
Then the whole surface is pulled onto the nearest sheets of the surface prediction, a few voxels
at most and ever more locally. In the end it is laid flat anew as a whole, see `rigid`.

A winding is a grid of points: rows run along the papyrus, columns along the scroll. Papyrus is flat
before it is rolled: this grid is the unrolled sheet. Each point is written with a confidence, see
`confidence`.

A whole scroll is worked through in parts of PART rows. The work files of the finished ones
stay until all are done, so a stopped run goes on where it was.
"""

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import confidence, field, rigid, store
from .contour import SPACING, trace
from .flatten import lay_flat
from .inputs import RAYS, facts, scan, write_surface
from .kernels import _surface_at
from .numbering import NONE, angles
from .rigid import slope
from .volumes import Window, walk

PULL = ((6.0, 5.0), (6.0, 3.5), (5.0, 2.5), (4.5, 1.8), (4.0, 1.2))  # reach in voxels, width of the smoothing in points
THICKEST = 9  # voxels; a thicker run of the prediction is not one sheet
ON_SHEET = 2.0  # voxels between surface and sheet at which a point counts as being on it
PART, OVER = 48, 10  # rows worked on at once, and how far each part goes beyond on both sides
# Windings worked on at once: laying one flat and writing it needs up to a few GB, and more threads than this
# mostly wait for one another in Python
AT_ONCE = 4
BEYOND = 200  # voxels along z beyond a part from which rays are read to tell how sure it is
EVERY = 3  # of the points in both directions one is written
NEAR, FEWEST = 5.0, 0.1  # width in points and share of the points on a sheet around a point, for it to be written
FOLDER = "windings"


# numba does not see edits to what is inlined from kernels.py, here and in contour.py: clear its cache after them
@nb.njit(nogil=True, cache=True)
def nearest_sheet(mask, points, normals, reach):
    """Signed way along the normal to the middle of the nearest predicted sheet, NaN where none is in reach."""
    rows, columns = points.shape[:2]
    out = np.full((rows, columns), np.nan, np.float32)
    half = int(np.ceil(reach)) + 3
    for i in range(rows):
        for j in range(columns):
            best, k = 1e9, -half
            while k <= half:
                start = k
                while k <= half and _surface_at(
                    mask,
                    points[i, j, 0] + k * normals[i, j, 0],
                    points[i, j, 1] + k * normals[i, j, 1],
                    points[i, j, 2] + k * normals[i, j, 2],
                ):
                    k += 1
                if k == start:
                    k += 1
                elif k - start <= THICKEST and abs((start + k - 1) / 2) < abs(best):
                    best = (start + k - 1) / 2
            if abs(best) <= reach:
                out[i, j] = best
    return out


def normals(points, sense):
    """Unit normals of the surface, pointing away from the axis."""
    n = np.cross(slope(points, 1), slope(points, 0))
    n *= (-1 if sense == "CW" else 1) / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return n


def blur(image, width):
    for axis in (0, 1):
        image = gaussian_filter1d(image, width, axis=axis, mode="nearest")
    return image


def room(points, winding_field, sense, step=3.0):
    """Voxels from each point across the sheet to halfway to the next winding."""
    ahead = step * normals(points, sense)
    there = np.isfinite(ahead).all(-1) & np.isfinite(points).all(-1)
    out = np.full(there.shape, np.inf)
    rise = winding_field((points + ahead)[there]) - winding_field((points - ahead)[there])
    out[there] = step / np.maximum(rise, 1e-3)
    return out


def settle(points, known, mask, sense, own=np.inf):
    """Pull a traced surface onto the predicted sheets. Returns points, normals and which points are on a sheet.

    own: how far from its first place a point may go. A sheet beyond that is nearer to another winding.
    """
    points, moved = points.copy(), np.zeros(known.shape)
    for reach, width in PULL:
        way = nearest_sheet(mask, points, normals(points, sense), reach)
        seen = (np.abs(moved + way) <= own) & known
        weight = blur(seen.astype(float), width)
        shift = blur(np.where(seen, way, 0), width) / np.maximum(weight, 1e-9) * np.clip(weight / 0.15, 0, 1)
        points += shift[..., None] * normals(points, sense)
        moved += shift
    normal = normals(points, sense)
    way = nearest_sheet(mask, points, normal, PULL[-1][0])
    on = (np.abs(way) <= ON_SHEET) & (np.abs(moved + way) <= own + 1)
    return points, normal, on & known


def turns(points, axis, sense):
    """How far around the axis the points of a surface lie, from 0 where the windings begin to 1."""
    return (angles(points.reshape(-1, 3), axis, sense) / (2 * np.pi)).reshape(points.shape[:-1])


def part_of_winding(winding, winding_field, axis, sense, heights, mask, laid=None):
    """One winding at these heights: its points, the ways across the sheet, which points are on a sheet, the
    number of the first column, and the places of the traced points. None where there is no such winding."""
    traced, known, _ = trace(winding_field, axis, sense, winding, heights, mask)
    if known.sum() < 100:
        return None
    flat, there, first, place = lay_flat(traced, known, laid)
    points, normal, on = settle(flat, there, mask, sense, room(flat, winding_field, sense))
    points[~there | (blur(on.astype(float), NEAR) < FEWEST)] = np.nan
    return (points, normal, on, first, place) if np.isfinite(points).any() else None


def unroll(scroll, folder, z_range=None, windings=None, every=EVERY, log=print):
    """Write every winding of the counted scroll in `folder` as a tifxyz surface. Returns how many."""
    folder = Path(folder)
    field.build(scroll, folder, z_range, log)
    everything = windings is None
    sense, windings = facts(folder)["spiral_outward_sense"], windings or (1, store.outermost(folder / RAYS))
    z0, z1 = z_range or (0, scroll.shape[0])
    begin, end = int(np.ceil(z0 / SPACING)), int((z1 - 1) // SPACING) + 1
    parts = [(max(a, begin), min(a + PART, end)) for a in range(begin // PART * PART, end, PART)]
    known = json.loads((folder / field.FOLDER / "field.json").read_text())
    work = _work_folder(folder / FOLDER / "work", dict(field=known, rows=[begin, end], windings=windings, every=every))
    file, numbers = lambda part: work / f"{part[0]:05d}.npz", range(windings[0], windings[1] + 1)
    window = Window(scroll, int(2 * (PART + 2 * OVER + 8) * SPACING), known["box"], only="surface")
    reach = lambda part: (int((part[0] - OVER - 4) * SPACING), int((part[1] + OVER + 4) * SPACING))
    with ThreadPoolExecutor(min(os.cpu_count(), AT_ONCE)) as pool:
        for part, (mask, _) in walk(window, [p for p in parts if not file(p).exists()], reach):
            rows = np.arange(max(part[0] - OVER, 0), min(part[1] + OVER, end))
            own = slice(part[0] - rows[0], part[1] - rows[0])
            here = field.read(folder, (rows[0] * SPACING, rows[-1] * SPACING))
            before = parts[parts.index(part) - 1] if part != parts[0] else None
            laid = _load(file(before), "laid") if before and file(before).exists() else {}

            rays = store.read(folder / RAYS, [h * SPACING + b for h, b in zip(part, (-BEYOND, BEYOND))])
            evidence = confidence.Evidence(rays, scroll.axis, sense) if "firmness" in rays else None

            def work_on(winding):
                found = part_of_winding(winding, here, scroll.axis, sense, rows * SPACING, mask, laid.get(winding))
                if found is None:
                    return None
                *grids, seen, first, place = found
                kept, skip = np.isfinite(grids[0][own, :, 0]), (-part[0] % every, -first % every)
                points, normal = (g[own][skip[0] :: every, skip[1] :: every].astype(np.float32) for g in grids)
                if evidence:
                    signs = evidence.of_winding(winding, here, points, normal, every * SPACING)
                    points = np.concatenate([points, signs], -1)
                out = dict(points=points, corner=np.array([part[0] + skip[0], first + skip[1]]) // every)
                out["laid"] = place[own][-OVER:].astype(np.float32)
                return out, (seen[own] & kept).sum(), kept.sum()

            done, on, total, counted = {}, 0, 0, here and (rays["winding"] != NONE).any()
            for w, answer in zip(numbers, pool.map(work_on, numbers if counted else ())):
                if answer is not None:
                    done |= {f"{key}_{w}": array for key, array in answer[0].items()}
                    on, total = on + answer[1], total + answer[2]
            half = file(part).with_suffix(".part.npz")
            np.savez(half, **done)
            half.rename(file(part))
            log(
                f"z {part[0] * SPACING:.0f} to {part[1] * SPACING:.0f}: {len(done) // 3} windings, "
                f"{on / max(total, 1):.0%} of their points on a predicted sheet"
            )

    def finish(w):
        points, step = _assembled([file(p) for p in parts], w), every * SPACING
        if points is None:
            return None
        points, signs = points[..., :3], np.nan_to_num(points[..., 3:])
        level = confidence.percent(signs, step) if signs.size else np.zeros(points.shape[:2])
        points, level = rigid.lay_flat(points, step, level[..., None], turns(points, scroll.axis, sense))
        if not np.isfinite(points).any():  # nothing of it could be laid flat
            return None
        more = dict(confidence=np.nan_to_num(level[..., 0]).clip(0, 100).round().astype(np.uint8)) if signs.size else {}
        name = f"w{w:03d}"
        return write_surface(folder / FOLDER / name, points, f"{scroll.name}_{name}", step, voxel, about, **more)

    voxel, about = scroll.facts.get("voxel_size_um"), scan(scroll.facts)
    with ThreadPoolExecutor(min(os.cpu_count(), AT_ONCE)) as pool:
        areas = {w: area for w, area in zip(numbers, pool.map(finish, numbers)) if area is not None}
    log(f"{sum(areas.values()):.0f} cm2 of papyrus")
    for left in (folder / FOLDER).glob("w[0-9]*") if everything else ():  # by an earlier count
        if int(left.name[1:]) not in areas:
            shutil.rmtree(left)
    shutil.rmtree(work)
    return len(areas)


def _work_folder(folder, settings):
    """The folder of the work files. Those of a run with other settings are thrown away."""
    text, file = json.dumps(settings), folder / "settings.json"
    if folder.exists() and not (file.exists() and file.read_text() == text):
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file.write_text(text)
    return folder


def _load(file, kind):
    """One kind of array of a work file, by winding."""
    with np.load(file) as arrays:
        return {int(k.split("_")[1]): arrays[k] for k in arrays.files if k.startswith(kind)}


def _assembled(files, winding):
    """The parts of a winding in one grid."""
    parts = []
    for file in files:
        with np.load(file) as arrays:
            if f"points_{winding}" in arrays.files and np.isfinite(arrays[f"points_{winding}"][..., 0]).any():
                parts.append((arrays[f"corner_{winding}"], arrays[f"points_{winding}"]))
    if not parts:
        return None
    low = np.min([corner for corner, _ in parts], 0)
    high = np.max([corner + points.shape[:2] for corner, points in parts], 0)
    out = np.full((*(high - low), parts[0][1].shape[2]), np.nan, np.float32)
    for corner, points in parts:
        r, c = corner - low
        out[r : r + points.shape[0], c : c + points.shape[1]] = points
    seen = np.flatnonzero(np.isfinite(out[..., 0]).any(0))
    return out[:, seen[0] : seen[-1] + 1]
