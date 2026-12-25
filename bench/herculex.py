"""Judge our windings beside the sheet of HerculeX, by the same patches of ATLAS-15k.

[HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka has laid out 14 scrolls, each as one strip of
tens of thousands of pieces (https://huggingface.co/datasets/broekzak/herculex_sheets). Ten of them are also in
our release. [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon holds small
surfaces that were traced on one sheet each. sheetwalk has never read them, and the pages of HerculeX do not
name them. This takes the patches that lie in some bands along the scroll, and prints for both, on the same points:

  on it     the share of the points that have a surface within 4 voxels
  kept      of pairs of points of one patch that are one letter apart, 2 to 3 mm along the patch, the share
            that are as far apart on the flat sheet, to within a tenth; of all pairs, and of those pairs of
            which both methods have both points
  sure      the same for our points with a confidence of 80 % or more

    python bench/herculex.py PHerc1203 OUT --keep KEPT/PHerc1203
    curl -L $release/PHerc1203-windings.tar.xz | python bench/herculex.py PHerc1203 - --keep KEPT/PHerc1203
    python bench/herculex.py --total KEPT/*.json

OUT is the folder made by `sheetwalk make` and `unroll`, or unpacked from the release; with `-` the archive of
the release is read from standard input and not written to the disk. The sheet of HerculeX is read from its three
large files over the network: all of `z.tif`, and of the other two every part that comes near the height of a
patch. That is 2 to 9 GB for a scroll. Needs `pip install pyarrow`. The last line prints several scrolls together.

What is the same for both. A square of the grid counts as surface if its four corners exist and none of its
sides is longer than twice the step of the grid, which is 8 voxels for HerculeX and 18 for ours; HerculeX's
page asks to break the mesh at such steps. The distance of a point is the exact distance to the nearest of
the two triangles of a square, so the step of a grid does not matter. A point may lie on a surface at more
than one place of the flat sheet: our windings overlap by 3 % of a turn, and the strip of HerculeX holds some
papyrus twice. A pair is kept if any two of these places, on one sheet, are at the right distance. One sheet
is one winding for us and the whole strip for HerculeX: two points on two different windings of ours are not
kept. Where the sheets lie close together, some surface is near any place at all, so everything is asked a
second time with every patch moved by 10 to 60 voxels across the scroll: that is what chance gives, in
brackets. Behind each number stands its 95 % range, from drawing the bands again 2,000 times.
"""

import argparse
import io
import json
import re
import struct
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import tifffile
from atlas import EVERY, FILES, SURE, Remote
from numba import njit
from surfaces import THICK, elsewhere

from sheetwalk import volumes
from sheetwalk.unroll import FOLDER

THEIRS = "https://huggingface.co/datasets/broekzak/herculex_sheets/resolve/main"
BAND, BANDS = 512, 12  # voxels along the scroll that make one band, and how many bands are drawn
FAR = 8.0  # voxels up to which the distance of a point from a surface is measured
SIDES = 2.0  # steps of its grid that a side of a square may be long, if it is to count as surface
ONE = 24.0  # voxels on the flat sheet within which two places of a point are one
PLACES = 4  # places of a point that are kept, the nearest ones
DRAWN, KEPT = 600, 150  # pairs that are drawn in a patch, and pairs one letter apart that are kept
LETTER = 2.0, 3.0  # mm
TENTH, QUARTER = 0.10, 0.25  # by how much a pair may be longer or shorter on the flat sheet
END = 0.06  # share of a row of a winding at both ends in which it may lie on its neighbour
MOVES = np.arange(-4, 5)  # voxels across the sheet by which a surface is moved as a check
DRAWS = 2000
PART = 48e6  # bytes of one file of HerculeX that are in memory at once
GAP = 65536  # values that are fetched rather than left out between two parts that are needed
WINDOW, LATTICE = 640, 32  # voxels of the cross-section that is kept for a picture, and where its corner may lie


@njit(nogil=True, cache=True)
def _first(keys, key):
    low, high = 0, len(keys)
    while low < high:
        middle = (low + high) >> 1
        if keys[middle] < key:
            low = middle + 1
        else:
            high = middle
    return low


@njit(nogil=True, cache=True, error_model="numpy")
def _nearest(pz, py, px, az, ay, ax, bz, by, bx, cz, cy, cx):
    """The point of the triangle a b c that is nearest to p, as the weights of b and c."""
    abz, aby, abx = bz - az, by - ay, bx - ax
    acz, acy, acx = cz - az, cy - ay, cx - ax
    apz, apy, apx = pz - az, py - ay, px - ax
    d1 = abz * apz + aby * apy + abx * apx
    d2 = acz * apz + acy * apy + acx * apx
    if d1 <= 0 and d2 <= 0:
        return 0.0, 0.0
    bpz, bpy, bpx = pz - bz, py - by, px - bx
    d3 = abz * bpz + aby * bpy + abx * bpx
    d4 = acz * bpz + acy * bpy + acx * bpx
    if d3 >= 0 and d4 <= d3:
        return 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return d1 / (d1 - d3), 0.0
    cpz, cpy, cpx = pz - cz, py - cy, px - cx
    d5 = abz * cpz + aby * cpy + abx * cpx
    d6 = acz * cpz + acy * cpy + acx * cpx
    if d6 >= 0 and d5 <= d6:
        return 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return 0.0, d2 / (d2 - d6)
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return 1.0 - w, w
    whole = va + vb + vc
    return vb / whole, vc / whole


@njit(nogil=True, cache=True, error_model="numpy")
def _touch(z, y, x, sure, row, sheet, step, most, points, keys, order, full, low, size, who, what, more):
    """Every square of a grid and every point that are less than FAR voxels apart. Returns how many there are.

    who: the point. what: how far the point is from the square along its normal and beside it, and its place on
    the flat sheet, down and along. more: the sheet and the confidence at the nearest point of the grid.
    """
    count, reach = 0, (FAR + most) ** 2
    nz, ny, nx = full.shape
    for r in range(z.shape[0] - 1):
        for c in range(z.shape[1] - 1):
            z00, z10, z01, z11 = z[r, c], z[r + 1, c], z[r, c + 1], z[r + 1, c + 1]
            if z00 <= 0 or z10 <= 0 or z01 <= 0 or z11 <= 0:
                continue
            mz = (z00 + z10 + z01 + z11) / 4
            kz = int((mz - low[0]) // size)
            if kz < 0 or kz >= nz:
                continue
            y00, y10, y01, y11 = y[r, c], y[r + 1, c], y[r, c + 1], y[r + 1, c + 1]
            if y00 <= 0 or y10 <= 0 or y01 <= 0 or y11 <= 0:
                continue
            my = (y00 + y10 + y01 + y11) / 4
            ky = int((my - low[1]) // size)
            if ky < 0 or ky >= ny:
                continue
            x00, x10, x01, x11 = x[r, c], x[r + 1, c], x[r, c + 1], x[r + 1, c + 1]
            if x00 <= 0 or x10 <= 0 or x01 <= 0 or x11 <= 0:
                continue
            mx = (x00 + x10 + x01 + x11) / 4
            kx = int((mx - low[2]) // size)
            if kx < 0 or kx >= nx or not full[kz, ky, kx]:
                continue
            ez, ey, ex = z10 - z00, y10 - y00, x10 - x00  # down the grid
            fz, fy, fx = z01 - z00, y01 - y00, x01 - x00  # along it
            if ez * ez + ey * ey + ex * ex > most * most or fz * fz + fy * fy + fx * fx > most * most:
                continue
            if (z11 - z10) ** 2 + (y11 - y10) ** 2 + (x11 - x10) ** 2 > most * most:
                continue
            if (z11 - z01) ** 2 + (y11 - y01) ** 2 + (x11 - x01) ** 2 > most * most:
                continue
            az, ay, ax = ey * fx - ex * fy, ex * fz - ez * fx, ez * fy - ey * fz  # across the sheet
            length = np.sqrt(az * az + ay * ay + ax * ax)
            if not length > 0:
                continue
            az, ay, ax = az / length, ay / length, ax / length
            for dz in range(-1, 2):
                if kz + dz < 0 or kz + dz >= nz:
                    continue
                for dy in range(-1, 2):
                    if ky + dy < 0 or ky + dy >= ny:
                        continue
                    key = ((kz + dz) * ny + ky + dy) * nx + kx - 1
                    k = _first(keys, key)
                    while k < len(keys) and keys[k] <= key + 2:
                        i = order[k]
                        k += 1
                        pz, py, px = points[i, 0], points[i, 1], points[i, 2]
                        if (pz - mz) ** 2 + (py - my) ** 2 + (px - mx) ** 2 >= reach:
                            continue
                        v, w = _nearest(pz, py, px, z00, y00, x00, z10, y10, x10, z11, y11, x11)
                        oz = pz - z00 - v * ez - w * (z11 - z00)
                        oy = py - y00 - v * ey - w * (y11 - y00)
                        ox = px - x00 - v * ex - w * (x11 - x00)
                        away, down, along = oz * oz + oy * oy + ox * ox, r + v + w, c + w
                        v, w = _nearest(pz, py, px, z00, y00, x00, z11, y11, x11, z01, y01, x01)
                        qz = pz - z00 - v * (z11 - z00) - w * fz
                        qy = py - y00 - v * (y11 - y00) - w * fy
                        qx = px - x00 - v * (x11 - x00) - w * fx
                        other = qz * qz + qy * qy + qx * qx
                        if other < away:
                            away, down, along, oz, oy, ox = other, r + v, c + v + w, qz, qy, qx
                        if not away < FAR * FAR:
                            continue
                        if count < len(who):
                            across = oz * az + oy * ay + ox * ax
                            who[count] = i
                            what[count, 0], what[count, 1] = across, np.sqrt(max(away - across * across, 0.0))
                            what[count, 2], what[count, 3] = (row + down) * step, along * step
                            more[count, 0] = sheet
                            more[count, 1] = sure[int(down + 0.5), int(along + 0.5)] if sure.shape[0] > 1 else 0
                            more[count, 2] = 0
                        count += 1
    return count


@njit(cache=True)
def _places(count, who, what, more, thick, one, most):
    """Of every point: how far the nearest square is, also with the surface moved across the sheet, its places on
    the flat sheet with their sheet and what `more` says of them, and the confidence at the nearest place."""
    away, moved = np.full(count, np.inf), np.full((count, 9), np.inf)
    where, sheet = np.full((count, most, 2), np.nan), np.full((count, most), -1, np.int64)
    mark, sure, found = np.zeros((count, most), np.int64), np.zeros(count), np.zeros(count, np.int64)
    order = np.argsort(who, kind="mergesort")
    start = 0
    while start < len(order):
        p, end = who[order[start]], start
        while end < len(order) and who[order[end]] == p:
            end += 1
        hits = order[start:end]
        far = np.empty(len(hits))
        for k, h in enumerate(hits):
            far[k] = np.sqrt(what[h, 0] ** 2 + what[h, 1] ** 2)
            for s in range(9):
                moved[p, s] = min(moved[p, s], np.sqrt((what[h, 0] - (s - 4)) ** 2 + what[h, 1] ** 2))
        nearest = np.argsort(far)
        away[p] = far[nearest[0]]
        if away[p] < thick:
            sure[p] = more[hits[nearest[0]], 1]
        for k in nearest:
            if far[k] >= thick:
                break
            h, new = hits[k], True
            for q in range(found[p]):
                beside = abs(where[p, q, 0] - what[h, 2]) < one and abs(where[p, q, 1] - what[h, 3]) < one
                if sheet[p, q] == more[h, 0] and beside:
                    new = False
            if new and found[p] < most:
                q = found[p]
                where[p, q, 0], where[p, q, 1], sheet[p, q], mark[p, q] = what[h, 2], what[h, 3], more[h, 0], more[h, 2]
                found[p] += 1
        start = end
    return away, moved, where, sheet, mark, sure, found


class Near:
    """Points in bins, and all pairs of a point and a square of a grid that are less than FAR voxels apart."""

    def __init__(self, points, most):
        self.points, self.most, self.size = np.ascontiguousarray(points, float), float(most), FAR + most
        self.low = np.floor(points.min(0)) - self.size
        at = ((self.points - self.low) // self.size).astype(np.int64)
        shape = at.max(0) + 2
        self.full = np.zeros(shape, bool)  # bins in which the middle of a square can lie that is near a point
        for shift in np.ndindex(3, 3, 3):
            self.full[tuple((at + shift - 1).T)] = True
        key = (at[:, 0] * shape[1] + at[:, 1]) * shape[2] + at[:, 2]
        self.order = np.argsort(key, kind="stable")
        self.keys = key[self.order]
        self.found = [(np.zeros(0, np.int32), np.zeros((0, 4), np.float32), np.zeros((0, 3), np.int32))]
        reach = int(FAR + 2 * most + 2)  # so far below or above a point a corner of a square near it can lie
        self.levels = np.zeros(int(points[:, 0].max()) + reach + 2, bool)
        for level in np.unique(points[:, 0].astype(int)):
            self.levels[max(level - reach, 1) : level + reach + 1] = True

    def __call__(self, z, y, x, sure=None, row=0, sheet=0, step=1.0):
        """Look at one grid, or at some rows of one, and keep what is near."""
        sure = np.zeros((1, 1), np.uint8) if sure is None else np.ascontiguousarray(sure, np.uint8)
        room = 400_000
        while True:
            who, what, more = np.zeros(room, np.int32), np.zeros((room, 4), np.float32), np.zeros((room, 3), np.int32)
            images = [np.ascontiguousarray(image, np.float32) for image in (z, y, x)]
            lookup = self.points, self.keys, self.order, self.full, self.low, self.size
            count = _touch(*images, sure, row, sheet, step, self.most, *lookup, who, what, more)
            if count <= room:
                self.found.append((who[:count].copy(), what[:count].copy(), more[:count].copy()))
                return self.found[-1]
            room = count

    def places(self):
        who, what, more = (np.concatenate(part) for part in zip(*self.found))
        names = "away", "moved", "where", "sheet", "mark", "sure", "found"
        return dict(zip(names, _places(len(self.points), who, what, more, THICK, ONE, PLACES)))


def cut(z, y, x, most, section, label):
    """Where the squares of a grid pass through a slice: lines y, x, y, x inside the window, each with a label."""
    height, top, left = section
    rows = np.flatnonzero((np.abs(z - height) <= most).any(1))  # a square in the slice has corners this near to it
    if not len(rows):
        return np.zeros((0, 5))
    first = max(rows[0] - 1, 0)
    z, y, x = (image[first : rows[-1] + 2] for image in (z, y, x))
    there = (z > 0) & (y > 0) & (x > 0)
    corners = [(slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1))]
    corners += [(slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None))]  # around the square
    low = np.minimum.reduce([np.where(there[k], z[k], np.inf) for k in corners])
    high = np.maximum.reduce([np.where(there[k], z[k], np.inf) for k in corners])
    r, c = np.nonzero((low <= height) & (high >= height) & np.isfinite(high))
    square = np.stack([np.stack([i[k][r, c] for i in (z, y, x)], -1) for k in corners], 1).astype(float)
    middle = square.mean(1)
    sides = np.linalg.norm(square - np.roll(square, 1, 1), axis=-1).max(1, initial=0)
    inside = (sides <= most) & (np.abs(middle[:, 1] - top - WINDOW / 2) < WINDOW / 2 + most)
    inside &= np.abs(middle[:, 2] - left - WINDOW / 2) < WINDOW / 2 + most
    square, r, c = square[inside], r[inside], c[inside]
    lines = []
    for corner in ((0, 1, 2), (0, 2, 3)):
        triangle = square[:, corner]
        over = triangle[..., 0] - height + 1e-4
        ends = np.zeros((len(triangle), 3, 2))
        passes = np.zeros((len(triangle), 3), bool)
        for k in range(3):
            a, b = k, (k + 1) % 3
            passes[:, k] = over[:, a] * over[:, b] < 0
            with np.errstate(all="ignore"):
                share = over[:, a] / (over[:, a] - over[:, b])
            ends[:, k] = triangle[:, a, 1:] + share[:, None] * (triangle[:, b, 1:] - triangle[:, a, 1:])
        two, i = passes.sum(1) == 2, np.arange(len(triangle))
        one, other = passes.argmax(1), 2 - passes[:, ::-1].argmax(1)
        lines.append(np.column_stack([ends[i, one], ends[i, other], label(r + first, c)])[two])
    return np.concatenate(lines)


class Far:
    """A file behind a URL, read in ranges. Where the URL is redirected, that address is asked for only once."""

    def __init__(self, url):
        volumes.read_file(volumes.BUCKET + "/none")  # makes the pool of connections
        self.url, self.there, self.size, self.bytes, self.asked = url, None, None, 0, 0

    def read(self, first, last):
        for wait in (1, 2, 4, 8, 16, 32, None):
            if self.there is None:
                answer = volumes._pool.request("GET", self.url, headers={"Range": "bytes=0-0"}, redirect=False)
                moved = answer.status in (301, 302, 303, 307, 308)
                self.there = urljoin(self.url, answer.headers["Location"]) if moved else self.url
            try:
                answer = volumes._pool.request("GET", self.there, headers={"Range": f"bytes={first}-{last}"})
                if answer.status == 206 and len(answer.data) == last - first + 1:
                    self.size = int(answer.headers["Content-Range"].rsplit("/", 1)[1])
                    self.bytes += len(answer.data)
                    self.asked += 1
                    return answer.data
            except OSError as error:
                answer = error
            if wait is None:
                raise OSError(f"{answer} for {self.url}")
            self.there = None
            time.sleep(wait)

    def strip(self):
        """Width, height and first byte of the image, if this is a TIFF file with one strip of plain float32."""
        head = self.read(0, 15)
        big = head[2] == 43
        if head[:2] != b"II" or head[2] not in (42, 43):
            raise ValueError(f"{self.url} is not a little-endian TIFF file")
        at, entry, form = (
            (struct.unpack("<Q", head[8:16])[0], 20, "<HHQQ")
            if big
            else (struct.unpack("<I", head[4:8])[0], 12, "<HHII")
        )
        count = struct.unpack("<Q" if big else "<H", self.read(at, at + (7 if big else 1)))[0]
        raw, tags = self.read(at + (8 if big else 2), at + (8 if big else 2) + entry * count - 1), {}
        for i in range(count):
            tag, kind, _, value = struct.unpack(form, raw[entry * i : entry * (i + 1)])
            tags[tag] = value & {3: 0xFFFF, 4: 0xFFFFFFFF}.get(kind, -1)
        width, height = tags[256], tags[257]
        plain = tags[258] == 32 and tags.get(259, 1) == 1 and tags.get(339) == 3 and tags.get(277, 1) == 1
        if not plain or tags[273] + 4 * width * height != self.size:
            raise ValueError(f"{self.url} is not one strip of plain float32")
        return width, height, tags[273]


def theirs(name, everywhere, section=None, sides=SIDES):
    """Look at the whole sheet of HerculeX: the points in bins with what was near, facts, and its lines in the slice."""
    base = f"{THEIRS}/{name}/{name}-hxm7-{volumes.catalog()[name]['volume']}/tifxyz"
    step = 1 / json.loads(volumes.read_file(f"{base}/meta.json"))["scale"][0]
    files = {c: Far(f"{base}/{c}.tif") for c in "zyx"}
    width, height, begin = files["z"].strip()
    if {files[c].strip() for c in "yx"} != {(width, height, begin)}:
        raise ValueError("the three files of the sheet differ")
    near, rows = Near(everywhere, sides * step), max(int(PART / 4 / width), 2)

    def part(first):
        last = min(first + rows + 1, height)  # one row more: the squares below the last row
        read = lambda c, a, b: np.frombuffer(files[c].read(begin + 4 * a, begin + 4 * b - 1), "<f4")
        z = read("z", width * first, width * last).reshape(-1, width)
        need = near.levels[np.maximum(np.clip(z, 0, len(near.levels) - 1).astype(np.int32), 0)].reshape(-1)
        ends = np.flatnonzero(np.diff(np.r_[False, need, False].astype(np.int8)))  # where a run of them begins, ends
        if not len(ends):
            return np.zeros((0, 5))
        y, x = (np.full(z.shape, -1, np.float32) for _ in "yx")
        apart = ends[2::2] - ends[1:-1:2] > GAP
        for a, b in zip(ends[::2][np.r_[True, apart]], ends[1::2][np.r_[apart, True]]):
            for c, image in (("y", y), ("x", x)):
                image.reshape(-1)[a:b] = read(c, width * first + a, width * first + b)
        near(z, y, x, None, first, 0, step)
        return cut(z, y, x, sides * step, section, lambda r, c: c) if section else np.zeros((0, 5))

    with ThreadPoolExecutor(3) as pool:
        lines = np.concatenate(list(pool.map(part, range(0, height - 1, rows))))
    read = {k: sum(getattr(f, k) for f in files.values()) for k in ("bytes", "asked")}
    return near, dict(step=step, width=width, height=height, **read), lines


def windings(out):
    """Every winding of ours: its number and its images z, y, x and confidence. out: a folder, or the open archive."""
    if isinstance(out, (str, Path)):
        for place in sorted((Path(out) / FOLDER).glob("w[0-9]*[0-9]")):
            yield int(place.name[1:]), *(tifffile.imread(place / f"{n}.tif") for n in ("z", "y", "x", "confidence"))
        return
    images = {}
    with tarfile.open(fileobj=out, mode="r|*") as archive:
        for member in archive:
            *_, name, file = ["", *member.name.split("/")]
            if member.isfile() and re.fullmatch(r"w\d+", name) and file.endswith(".tif"):
                images.setdefault(name, {})[file[:-4]] = tifffile.imread(io.BytesIO(archive.extractfile(member).read()))
                if len(images[name]) == 4:
                    whole = images.pop(name)
                    yield int(name[1:]), *(whole[n] for n in ("z", "y", "x", "confidence"))


def ours(out, everywhere, section=None, sides=SIDES):
    """Look at all our windings, in the same way. Marks the places at the beginning (1) and the end (2) of a winding."""
    near, lines, count = None, [], 0
    for number, z, y, x, sure in windings(out):
        there = (z > 0) & (y > 0) & (x > 0)
        if near is None:  # the step of the grid: how far apart its points are
            apart = np.linalg.norm(np.diff(np.stack([z, y, x], -1).astype(float), axis=1), axis=-1)
            step = float(np.round(np.median(apart[there[:, 1:] & there[:, :-1]])))
            near = Near(everywhere, sides * step)
        _, what, more = near(z, y, x, sure, 0, number, step)
        first, last = there.argmax(1), there.shape[1] - 1 - there[:, ::-1].argmax(1)
        row = np.clip(np.round(what[:, 2] / step).astype(int), 0, len(first) - 1)
        along, margin = what[:, 3] / step, END * (last - first)[row]
        more[:, 2] = (along - first[row] <= margin) + 2 * (last[row] - along <= margin)
        if section:
            lines.append(cut(z, y, x, sides * step, section, lambda r, c, n=number: np.full(len(r), n)))
        count += 1
    return near, {"step": step, "windings": count}, np.concatenate(lines) if lines else np.zeros((0, 5))


def _grid(column, row):
    """One patch out of a column of the dataset, as an array."""
    lines = column.slice(row, 1).combine_chunks().flatten()
    return lines.flatten().to_numpy(zero_copy_only=False).reshape(len(lines), -1)


def patches(name, seed=0, bands=BANDS):
    """The patches of a scroll that lie in the bands that are drawn.

    Returns what is known of them, the patches as number, band and nodes z, y, x with NaN where there is none,
    and for the picture the slice through which most of them pass with their nodes within one voxel of it.
    """
    import pyarrow.parquet as parquet

    tables, where = [parquet.ParquetFile(Remote(url)) for url in FILES], []
    for file, table in enumerate(tables):
        known = table.read(columns=["scroll", "scan", "voxel_um", "centre_xyz", "box_min_xyz", "box_max_xyz"])
        for row, line in enumerate(known.to_pylist()):
            if line["scroll"] == name:
                span = line["box_min_xyz"][2], line["box_max_xyz"][2]
                where.append((file, row, line["centre_xyz"][2] // BAND, *span, line["voxel_um"], str(line["scan"])))
    if not where:
        return None, [], None
    file, row, band, low, high, voxel = (np.array(k) for k in list(zip(*where))[:6])
    held = np.unique(band)
    drawn = held if len(held) <= bands else np.sort(np.random.default_rng(seed).choice(held, bands, replace=False))
    judged = np.flatnonzero(np.isin(band, drawn))
    levels = np.arange(int(low[judged].min()), int(high[judged].max()) + 1)
    through = ((low[judged, None] <= levels) & (levels <= high[judged, None])).sum(0)
    height = int(levels[through.argmax()])
    facts = {"scroll": name, "voxel_um": float(voxel[0]), "scans": sorted({w[6] for w in where}), "patches": len(where)}
    facts |= {"bands": [int(b) for b in drawn], "held": len(held), "seed": seed, "height": height}
    found, dots = {}, []
    for f in np.unique(file[judged]):
        rows = judged[file[judged] == f]
        grids = []
        for k in "zyx":
            column = tables[f].read(columns=[k])[k]
            grids.append([_grid(column, row[n]) for n in rows])
        for n, *grid in zip(rows, *grids):
            nodes = np.stack(grid, -1).astype(float)
            nodes[~(nodes > 0).all(-1)] = np.nan
            close = nodes[np.abs(nodes[..., 0] - height) <= 1]
            dots.append(np.column_stack([np.full(len(close), n), close[:, 1:]]))
            found[n] = nodes[::EVERY, ::EVERY].copy()
    return facts, [(int(n), int(band[n]), found[n]) for n in judged], np.concatenate(dots)


def window(dots):
    """The corner y, x of the square that holds nodes of the most patches, and among these the most nodes."""
    at = (dots[:, 1:] // LATTICE).astype(int)
    span, shape = WINDOW // LATTICE, at.max(0) + 2
    held, nodes = np.zeros(shape, int), np.zeros(shape, int)
    for n in np.unique(dots[:, 0]):
        own = np.zeros(shape + 1, int)
        np.add.at(own, tuple(at[dots[:, 0] == n].T + 1), 1)
        own = own.cumsum(0).cumsum(1)
        inside = np.zeros(shape, int)
        for i in range(shape[0]):  # the square whose corner is i, j holds the cells i to i + span - 1
            a = min(i + span, shape[0])
            b = np.minimum(np.arange(shape[1]) + span, shape[1])
            inside[i] = own[a, b] - own[i, b] - own[a, np.arange(shape[1])] + own[i, np.arange(shape[1])]
        held += inside > 0
        nodes += inside
    best = np.unravel_index(np.argmax(held * (nodes.max() + 1) + nodes), shape)
    return int(best[0] * LATTICE), int(best[1] * LATTICE)


def letters(nodes, voxel, chance):
    """Pairs of nodes of a patch that are one letter apart: their numbers among the nodes that exist, and how long
    the line between them is on the patch, which is straight in the grid of the patch."""
    there = np.isfinite(nodes).all(-1)
    at = np.argwhere(there)
    if len(at) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    a = chance.integers(0, len(at), DRAWN)
    b = (a + chance.integers(1, len(at), DRAWN)) % len(at)
    steps = np.ceil(2 * np.hypot(*(at[b] - at[a]).T))  # of half a node
    share = np.minimum(np.arange(int(steps.max()) + 1) / steps[:, None], 1)
    place = at[a, None] + share[..., None] * (at[b] - at[a])[:, None]  # pairs, steps, 2
    corner = np.minimum(np.floor(place).astype(int), np.array(there.shape) - 2).clip(0)
    part = place - corner
    line, inside = np.zeros(place.shape[:2] + (3,)), np.ones(place.shape[:2], bool)
    safe = np.nan_to_num(nodes)
    for i in (0, 1):
        for j in (0, 1):
            r = np.minimum(corner[..., 0] + i, there.shape[0] - 1)
            c = np.minimum(corner[..., 1] + j, there.shape[1] - 1)
            weight = np.abs(1 - i - part[..., 0]) * np.abs(1 - j - part[..., 1])
            inside &= there[r, c] | (weight < 1e-9)
            line += weight[..., None] * safe[r, c]
    long = np.linalg.norm(np.diff(line, axis=1), axis=-1).sum(1)
    good = inside.all(1) & (long >= LETTER[0] * 1000 / voxel) & (long <= LETTER[1] * 1000 / voxel)
    good = np.flatnonzero(good)[:KEPT]
    return np.column_stack([a, b])[good], long[good]


def flat(pairs, long, places):
    """How far apart the two points of every pair are on the flat sheet: of all their places on one sheet the two
    whose distance comes nearest to the true one. NaN where they have no places on one sheet."""
    a, b = pairs.T
    apart = np.linalg.norm(places["where"][a][:, :, None] - places["where"][b][:, None], axis=-1)
    same = (places["sheet"][a][:, :, None] == places["sheet"][b][:, None]) & (places["sheet"][a][:, :, None] >= 0)
    apart = np.where(same, apart, np.nan).reshape(len(pairs), -1)
    off = np.abs(apart - long[:, None])
    return apart[np.arange(len(pairs)), np.where(np.isnan(off), np.inf, off).argmin(1)]


def kept(pairs, long, places, within):
    """Which pairs are as far apart on the flat sheet as on the patch, to within the given share; and which have
    places on one sheet at all."""
    apart = flat(pairs, long, places)
    with np.errstate(invalid="ignore"):
        return np.abs(apart / long - 1) <= within, np.isfinite(apart)


def counts(band, pair_band, pairs, long, us, them):
    """What is counted, band by band: for every share its name, what is counted and of how many."""
    out, bands = {}, np.unique(band)
    ours_on, theirs_on = us["away"] < THICK, them["away"] < THICK
    firm = ours_on & (us["sure"] >= SURE)

    def add(name, top, bottom, by):
        out[name] = [[int((top & bottom)[by == b].sum()) for b in bands], [int(bottom[by == b].sum()) for b in bands]]

    every = np.ones(len(band), bool)
    for name, method in (("sheetwalk", us), ("HerculeX", them)):
        for reach in (2, 4, 8):
            add(f"{name} within {reach}", method["away"] < reach, every, band)
        add(f"{name} twice", method["found"] > 1, method["away"] < THICK, band)
        for move, far in zip(MOVES, method["moved"].T):
            add(f"{name} moved {move:+d}", far < THICK, every, band)
    two = (us["found"] == 2) & (np.abs(us["sheet"][:, 0] - us["sheet"][:, 1]) == 1)
    upper = us["sheet"][:, :2].argmax(1)  # the end of a winding lies on the beginning of the next
    each = np.arange(len(band))
    seam = two & (us["mark"][each, upper] & 1 > 0) & (us["mark"][each, 1 - upper] & 2 > 0)
    add("sheetwalk twice, not at a seam", (us["found"] > 1) & ~seam, ours_on, band)
    add("sure of all", firm, every, band)
    add("sure of ours", firm, ours_on, band)
    add("sure and HerculeX", theirs_on, firm, band)
    a, b = pairs.T
    can = {"sheetwalk": ours_on[a] & ours_on[b], "HerculeX": theirs_on[a] & theirs_on[b]}
    both, sure, all_pairs = can["sheetwalk"] & can["HerculeX"], firm[a] & firm[b], np.ones(len(pairs), bool)
    add("pairs both", both, all_pairs, pair_band)
    add("pairs sure", sure, all_pairs, pair_band)
    for name, method in (("sheetwalk", us), ("HerculeX", them)):
        add(f"{name} can", can[name], all_pairs, pair_band)
        add(f"{name} can, sure", can[name], sure, pair_band)
        for word, within in (("tenth", TENTH), ("quarter", QUARTER)):
            good, same = kept(pairs, long, method, within)
            add(f"{name} kept {word}", good, all_pairs, pair_band)
            add(f"{name} kept {word}, both", good, both, pair_band)
            add(f"{name} kept {word}, sure", good, sure, pair_band)
            add(f"{name} kept {word}, sure and both", good, sure & both, pair_band)
        add(f"{name} two sheets", ~same, can[name], pair_band)
    return out


def spread(tops, bottoms, draws=DRAWS):
    """A share and its 95 % range, from drawing the bands of every scroll again, always in the same way.

    tops, bottoms: for every scroll what is counted, band by band. With two lines per scroll, for two methods,
    this gives the difference between their shares.
    """
    chance = np.random.default_rng(0)
    tops, bottoms = ([np.atleast_2d(np.asarray(a, float)) for a in part] for part in (tops, bottoms))

    def whole(pick):
        with np.errstate(invalid="ignore", divide="ignore"):
            return sum(t[:, k].sum(1) for t, k in zip(tops, pick)) / sum(b[:, k].sum(1) for b, k in zip(bottoms, pick))

    value = whole([np.arange(t.shape[1]) for t in tops])
    again = np.array([whole([chance.integers(0, t.shape[1], t.shape[1]) for t in tops]) for _ in range(draws)])
    value, again = (value[0] - value[1], again[:, 0] - again[:, 1]) if len(value) == 2 else (value[0], again[:, 0])
    if not np.isfinite(again).any():
        return float(value), np.nan, np.nan
    return float(value), *(float(v) for v in np.nanpercentile(again, (2.5, 97.5)))


def share(counted, name, methods=None, draws=DRAWS):
    """The share of that name over some scrolls with its range, or how far ahead the first of two methods is."""
    if methods is None:
        return spread([c[name][0] for c in counted], [c[name][1] for c in counted], draws)
    tops, bottoms = ([[c[f"{m} {name}"][k] for m in methods] for c in counted] for k in (0, 1))
    return spread(tops, bottoms, draws)


def show(real, chance):
    """Print the shares of some scrolls together. real, chance: for every scroll what `counts` gives."""
    both = "sheetwalk", "HerculeX"

    def one(name, by_chance=True):
        value, low, high = share(real, name)
        beside = f" ({100 * share(chance, name, draws=1)[0]:.0f})" if by_chance else ""
        return f"{f'{value:.1%}{beside}  {100 * low:.1f} to {100 * high:.1f}':30s}"

    def two(text, name, by_chance=True):
        value, low, high = share(real, name, both)
        ahead = f"{100 * value:+.1f}  {100 * low:+.1f} to {100 * high:+.1f}"
        print(f"{text:46s}{one(f'sheetwalk {name}', by_chance)}{one(f'HerculeX {name}', by_chance)}{ahead}")

    count = lambda name, k=1: sum(sum(r[name][k]) for r in real)
    print(f"{'':46s}{'sheetwalk':30s}{'HerculeX':30s}sheetwalk ahead by")
    print(f"points: {count('sheetwalk within 4'):,d}")
    two("  a surface within 4 voxels", "within 4")
    two("  within 2 voxels", "within 2")
    two("  within 8 voxels", "within 8")
    two("  of those within 4: at two places or more", "twice")
    print(f"{'  the same, without the seams of ours':46s}{one('sheetwalk twice, not at a seam')}")
    print(f"pairs one letter apart: {count('sheetwalk can'):,d}")
    two("  both points on the surface", "can")
    two("  kept to a tenth, of all pairs", "kept tenth")
    two(f"  of the {count('sheetwalk kept tenth, both'):,d} pairs that both have", "kept tenth, both")
    two("  kept to a quarter, of all pairs", "kept quarter")
    two("  of the pairs that both have", "kept quarter, both")
    two("  of its pairs: on two sheets only", "two sheets")
    print(f"where our confidence is {SURE} % or more")
    print(f"{'  points, of all':46s}{one('sure of all', False)}")
    print(f"{'  points, of those on our surface':46s}{one('sure of ours', False)}")
    print(f"{'  of these: on the surface of HerculeX':46s}{'':30s}{one('sure and HerculeX', False)}")
    print(f"  pairs of two such points: {count('pairs sure', 0):,d}")
    two("  both points on the surface", "can, sure")
    two("  kept to a tenth", "kept tenth, sure")
    shared = "kept tenth, sure and both"
    two(f"  of the {count(f'sheetwalk {shared}'):,d} that HerculeX has too", shared)
    two("  kept to a quarter", "kept quarter, sure")
    print("check: a surface within 4 voxels, if the surface is moved across the sheet by so many voxels")
    for name in both:
        moved = [count(f"{name} moved {m:+d}", 0) / count(f"{name} moved {m:+d}") for m in MOVES]
        print(f"  {name:10s} " + "  ".join(f"{m:+d}: {v:.1%}" for m, v in zip(MOVES, moved)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll", nargs="?")
    parser.add_argument(
        "out", nargs="?", help="folder of our windings, or - for the archive of the release on standard input"
    )
    parser.add_argument("--seed", type=int, default=0, help="for the draw of the bands")
    parser.add_argument("--bands", type=int, default=BANDS, help="how many bands are drawn")
    parser.add_argument("--sides", type=float, default=SIDES, help="steps that a side of a square may be long")
    parser.add_argument(
        "--keep", type=Path, help="write the counts of every band to KEEP.json, and what one_place.py draws to KEEP.npz"
    )
    parser.add_argument("--total", type=Path, nargs="+", help="only print these .json files of --keep as one table")
    args = parser.parse_args()
    if args.total:
        scrolls = [json.loads(file.read_text()) for file in args.total]
        print(f"{len(scrolls)} scrolls: {', '.join(k['facts']['scroll'] for k in scrolls)}")
        return show([k["real"] for k in scrolls], [k["chance"] for k in scrolls])
    if not args.out:
        parser.error("name a scroll and the folder of our windings, or --total and the files that --keep has written")

    began = time.time()
    out = io.BytesIO(sys.stdin.buffer.read()) if args.out == "-" else args.out  # all at once: a sender does not wait
    facts, found, dots = patches(args.scroll, args.seed, args.bands)
    if not found:
        print(f"{args.scroll}: no patches")
        return
    if not all(volumes.catalog()[args.scroll]["volume"] in scan for scan in facts["scans"]):
        print(f"{args.scroll}: the patches lie in the scans {facts['scans']}, not in the one of our windings")
        return
    points = [nodes[np.isfinite(nodes).all(-1)] for _, _, nodes in found]
    sizes = [len(p) for p in points]
    number, band = (np.repeat([f[k] for f in found], sizes) for k in (0, 1))
    points, start = np.concatenate(points), np.cumsum([0, *sizes])
    drawn = [letters(nodes, facts["voxel_um"], np.random.default_rng([0, n])) for n, _, nodes in found]
    pairs = np.concatenate([pair + first for (pair, _), first in zip(drawn, start)])
    long = np.concatenate([far for _, far in drawn])
    section = (facts["height"], *window(dots)) if len(dots) else None
    print(
        f"{args.scroll}: {len(facts['bands'])} of the {facts['held']} bands of {BAND} voxels that hold a patch, "
        f"{len(found)} of {facts['patches']} patches, {len(points):,d} points, {time.time() - began:.0f} s",
        flush=True,
    )

    everywhere = np.concatenate([points, elsewhere(points, number)])  # the second half: what chance gives
    places, lines = {}, {}
    near, facts["sheetwalk"], lines["sheetwalk"] = ours(out, everywhere, section, args.sides)
    places["sheetwalk"] = near.places()
    del near, out  # the archive is large
    about = facts["sheetwalk"]
    took = f"{time.time() - began:.0f} s"
    print(f"  sheetwalk: {about['windings']} windings, points {about['step']:.0f} voxels apart, {took}", flush=True)
    near, facts["HerculeX"], lines["HerculeX"] = theirs(args.scroll, everywhere, section, args.sides)
    places["HerculeX"] = near.places()
    del near
    about = facts["HerculeX"]
    print(
        f"  HerculeX: {about['width']:,d} x {about['height']:,d} points {about['step']:.0f} voxels apart, "
        f"{about['bytes'] / 1e9:.1f} GB read, {time.time() - began:.0f} s",
        flush=True,
    )
    facts |= {"judged": len(found), "points": len(points), "pairs": len(pairs), "sides": args.sides}
    half = lambda name, part: {k: v[part] for k, v in places[name].items()}
    real, chance = (
        counts(band, band[pairs[:, 0]], pairs, long, half("sheetwalk", part), half("HerculeX", part))
        for part in (slice(None, len(points)), slice(len(points), None))
    )
    show([real], [chance])
    if args.keep:
        args.keep.parent.mkdir(parents=True, exist_ok=True)
        kept_as = lambda ending: args.keep.with_name(args.keep.name + ending)
        kept_as(".json").write_text(json.dumps({"facts": facts, "real": real, "chance": chance}))
        np.savez_compressed(kept_as(".npz"), section=np.array(section or (0, 0, 0)), dots=dots, **lines)


if __name__ == "__main__":
    main()
