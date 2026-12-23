"""Compare a store with segments: meshes that people checked, each of them on one sheet.

Along a segment the count must go up by one per turn and never otherwise. For every segment this
prints how many counted sheets lie on it, which share of them agrees with the count most of them
have, and where the segment starts and ends in this count: 21.40 means winding 21, four tenths
of a turn after its beginning.

Segments named after their winding (w023, w024, ...) are one turn long and continue each other.
They are also judged together: all of them have to fit to the count with one and the same shift.
Where two of them run on the same sheet they contradict each other, and are not asked.

    python bench/segments.py PHerc1447/winding_inference PHerc1447/umbilicus.json SEGMENT...

A SEGMENT is a tifxyz folder or its URL. If it was made on a scan with finer voxels than those
of the store, say with --scale how many of them make one voxel of the store.
"""

import argparse
import re
from io import BytesIO

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from sheetwalk import store
from sheetwalk.numbering import angles
from sheetwalk.volumes import Axis, read_file

THICK = 4.0  # voxels from a segment within which a crossing is on the same sheet
FEW = 100  # crossings on a segment below which it says nothing


def follow(turn):
    """The turns along a mesh, NaN where it has no vertex, continued without a jump.

    The fullest row is continued first, then the rows beside it, one after the other.
    """
    out = np.full(turn.shape, np.nan)
    start = np.isfinite(turn).sum(1).argmax()
    for rows in (range(start, len(turn)), range(start - 1, -1, -1)):
        last = start
        for i in rows:
            here = np.flatnonzero(np.isfinite(turn[i]))
            both = np.flatnonzero(np.isfinite(turn[i]) & np.isfinite(out[last]))
            if i != start and not len(both):
                continue  # a part that hangs together with nothing so far
            line = np.unwrap(turn[i, here], period=1)
            if i != start:
                line += np.round(np.median(out[last, both] - line[np.searchsorted(here, both)]))
            out[i, here], last = line, i
    return out


def segment(url, scale, z_range):
    """Vertices z, y, x of the rows of a segment that reach into z_range, NaN where it has none."""
    z, y, x = (tifffile.imread(BytesIO(read_file(f"{url.rstrip('/')}/{n}.tif"))) for n in "zyx")
    rows = np.flatnonzero(((z / scale > z_range[0]) & (z / scale < z_range[1])).any(1))
    rows = slice(rows[0], rows[-1] + 1) if len(rows) else slice(0)
    points = np.stack([z[rows], y[rows], x[rows]], -1).astype(np.float32)
    return np.where((points > 0).all(-1, keepdims=True), points / scale, np.nan)


def compare(vertices, points, counted, axis, sense):
    """Crossings on the segment, count minus turns along it for each of them, and its two ends."""
    if min(vertices.shape[:2]) < 2:
        return np.zeros(0, int), np.zeros(0), np.nan, np.nan
    along = follow(angles(vertices.reshape(-1, 3), axis, sense).reshape(vertices.shape[:2]) / (2 * np.pi))
    across = np.cross(np.gradient(vertices, axis=0), np.gradient(vertices, axis=1))
    with np.errstate(invalid="ignore"):
        across /= np.linalg.norm(across, axis=-1, keepdims=True)
    good = np.isfinite(along) & np.isfinite(across).all(-1)
    if not good.any():
        return np.zeros(0, int), np.zeros(0), np.nan, np.nan
    edge = np.nanmedian(np.linalg.norm(np.diff(vertices, axis=1), axis=-1))
    vertices, across, along = vertices[good], across[good], along[good]
    distance, i = cKDTree(vertices).query(points, distance_upper_bound=edge + THICK)
    near = np.flatnonzero(np.isfinite(distance))
    near = near[np.abs(((points[near] - vertices[i[near]]) * across[i[near]]).sum(1)) < THICK]
    return near, np.round(counted[near] - along[i[near]]), *np.percentile(along, (0.5, 99.5))


def majority(values):
    values, votes = np.unique(values, return_counts=True)
    return values[votes.argmax()], votes.max() / votes.sum()


def chained(named):
    """Shift for each numbered segment that makes it start where the one before it ends."""
    end, last, shifts = None, None, []
    for number, _, _, first, stop in named:
        shifts.append(0 if end is None else np.round(end + number - last - 1 - first))
        end, last = stop + shifts[-1], number
    return shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store")
    parser.add_argument("umbilicus")
    parser.add_argument("segments", nargs="+")
    parser.add_argument("--scale", type=float, default=1, help="voxels of the segments per voxel of the store")
    args = parser.parse_args()

    axis, rays = Axis.read(args.umbilicus), store.read(args.store)
    sense = rays["manifest"]["numbering"]["spiral_outward_sense"]
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    known = rays["winding"] != np.iinfo(np.int16).min
    points = rays["origin"][ray[known]] + rays["t"][known, None] * rays["step"][ray[known]]
    counted = rays["winding"][known] + angles(points, axis, sense) / (2 * np.pi)
    z_range = points[:, 0].min() - 2 * THICK, points[:, 0].max() + 2 * THICK

    print("segment                       sheets  agree    from      to")
    named = []
    for url in args.segments:
        name = re.sub(r"^\d+-", "", url.rstrip("/").split("/segments/")[-1].split("/")[0])
        near, offset, first, last = compare(segment(url, args.scale, z_range), points, counted, axis, sense)
        if len(near) < FEW:
            print(f"{name[:28]:28s} {len(near):7d}")
            continue
        most, share = majority(offset)
        print(f"{name[:28]:28s} {len(near):7d}  {share:.3f} {first + most:7.2f} {last + most:7.2f}")
        if number := re.match(r"w(\d+)(_|$)", name):
            named.append((int(number[1]), near, offset, first, last))
    if len(named) > 1:
        named.sort(key=lambda s: s[0])
        crossing = np.concatenate([s[1] for s in named])
        offset = np.concatenate([s[2] - shift for s, shift in zip(named, chained(named))])
        winding = counted[crossing] - offset
        low, high = np.full((2, len(points)), np.nan)
        np.fmin.at(low, crossing, winding), np.fmax.at(high, crossing, winding)
        alone = (high - low)[crossing] < 0.5
        off = np.abs(offset[alone] - majority(offset[alone])[0])
        print(
            f"\nwindings {named[0][0]} to {named[-1][0]}, one shift for all: {np.mean(off == 0):.1%} of {len(off)} sheets"
        )
        print(f"have the right number, {np.mean(off <= 1):.1%} are right within one winding")
        print(f"left out: {np.sum(~alone)} on which two windings of the segments run")


if __name__ == "__main__":
    main()
