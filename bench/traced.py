"""What people traced and counted, read from the public folder: fibres, verified patches, and clicked
rows, strips and points of PHerc. Paris 4, and the segments of every scroll.

All points are z, y, x in voxels of the surface prediction. Turns are counted around the axis,
along each patch or fibre on its own, from an arbitrary start.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import quote

import numpy as np
import tifffile

from sheetwalk.volumes import BUCKET, read_file

SPIRAL = f"{BUCKET}/PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150"
FINER = 4  # voxels of the scan the fibres were traced on per voxel here
STEP = 10.0  # voxels between two points of a fibre
FEW = 20  # points of a fibre in the range below which it says nothing


def listing(folder, kind):
    """All files ("Key") or folders ("Prefix") in a public folder."""
    prefix, found, more = folder.removeprefix(f"{BUCKET}/") + "/", [], ""
    while more is not None:
        page = read_file(f"{BUCKET}/?list-type=2&delimiter=/&prefix={prefix}{more}").decode()
        found += [name for name in re.findall(f"<{kind}>([^<]+)</{kind}>", page) if name != prefix]
        token = re.search("<NextContinuationToken>([^<]+)<", page)
        more = f"&continuation-token={quote(token[1])}" if token else None
    return [f"{BUCKET}/{name.rstrip('/')}" for name in found]


def mesh(url, scale=1.0):
    """Vertices of a tifxyz folder, on disk or public, NaN where there are none."""
    points = np.stack([tifffile.imread(BytesIO(read_file(f"{url.rstrip('/')}/{n}.tif"))) for n in "zyx"], -1)
    return np.where((points > 0).all(-1, keepdims=True), points / scale, np.nan).astype(np.float32)


def segments(scroll):
    """Name, address and scale of every published segment that lies on the scan of the predictions."""
    folders = listing(f"{BUCKET}/{scroll.name}/segments", "Prefix")
    with ThreadPoolExecutor(16) as pool:
        meshes = pool.map(lambda folder: listing(f"{folder}/mesh", "Prefix"), folders)
    out = []
    for folder, urls in zip(folders, meshes):
        for url in urls:
            if voxel := re.search(rf"-on-{scroll.facts['volume']}-([\d.]+)um.tifxyz$", url):
                out.append((folder.rsplit("/", 1)[-1], url, scroll.facts["voxel_size_um"] / float(voxel[1])))
    return out


def counted_rows(axis, z_range):
    """Name, points z y x and human numbers of all rows with at least four sheets, axis first."""
    file = json.loads(read_file(f"{SPIRAL}/relative_windings.json"))
    for row in file["collections"].values():
        points = [(*p["p"][::-1], p["wind_a"]) for p in row["points"].values() if p.get("wind_a") is not None]
        if len(points) < 4:
            continue
        points = np.array(sorted(points, key=lambda p: p[3]))
        away = np.linalg.norm(points[:, 1:3] - axis(points[:, 0]), axis=1)
        if away[-1] < away[0]:
            points = points[::-1]
        if points[:, 0].min() >= z_range[0] and points[:, 0].max() < z_range[1]:
            yield row["name"], points[:, :3], points[:, 3]


def clicked_strips(z_range):
    """Points z y x of all strips that people clicked along one sheet."""
    file = json.loads(read_file(f"{SPIRAL}/same_windings.json"))
    for strip in file["collections"].values():
        points = np.array([p["p"][::-1] for _, p in sorted(strip["points"].items(), key=lambda p: int(p[0]))])
        if len(points) > 1 and points[:, 0].min() >= z_range[0] and points[:, 0].max() < z_range[1]:
            yield points


def absolute_points(z_range):
    """Points z y x that people numbered from the axis, and their numbers."""
    file = json.loads(read_file(f"{SPIRAL}/abs_winding.json"))
    clicked = [p for c in file["collections"].values() for p in c["points"].values() if p.get("wind_a") is not None]
    points, number = np.array([p["p"][::-1] for p in clicked]), np.array([p["wind_a"] for p in clicked])
    inside = (points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1])
    return points[inside], number[inside]


def fibres(axis, z_range):
    """Number of the fibre, points, and turns since its beginning."""
    with ThreadPoolExecutor(16) as pool:
        files = list(pool.map(read_file, [f for f in listing(f"{SPIRAL}/eval_fibers", "Key") if f.endswith("json")]))
    out = []
    for number, file in enumerate(files):
        line = np.array(json.loads(file)["line_points"], float)[:, ::-1] / FINER
        length = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        points = np.stack([np.interp(np.arange(0, length[-1], STEP), length, c) for c in line.T], 1)
        y, x = (points[:, 1:] - axis(points[:, 0])).T
        turns = np.unwrap(np.arctan2(y, x)) / (2 * np.pi)
        inside = (points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1])
        if inside.sum() >= FEW:
            out.append((np.full(inside.sum(), number), points[inside], turns[inside]))
    return [np.concatenate(part) for part in zip(*out)]


def strips(axis, z_range):
    """Number of the strip, points, and turns since its beginning, for the strips clicked along one sheet."""
    out = []
    for number, points in enumerate(clicked_strips(z_range)):
        y, x = (points[:, 1:] - axis(points[:, 0])).T
        out.append((np.full(len(points), number), points, np.unwrap(np.arctan2(y, x)) / (2 * np.pi)))
    return [np.concatenate(part) for part in zip(*out)]


def patches(z_range):
    """Meshes of the verified patches that reach into this range."""
    folders = listing(f"{SPIRAL}/verified_patches", "Prefix")

    def load(folder):
        box = np.array(json.loads(read_file(f"{folder}/meta.json"))["bbox"], float)
        if box[1, 2] < z_range[0] or box[0, 2] >= z_range[1]:
            return None
        return mesh(folder)

    with ThreadPoolExecutor(48) as pool:
        return [m for m in pool.map(load, folders) if m is not None]
