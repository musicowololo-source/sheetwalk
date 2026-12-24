"""Judge the windings of a scroll by the patches of ATLAS-15k.

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon holds 14,678 small surfaces from 28
scrolls, each of them traced on one sheet, about 4 mm wide. sheetwalk has never read them. This prints which share of
their points has one of our windings within 4 voxels, which share of these has the same winding as the rest of its
patch, and the same for the points of which sheetwalk says that it is sure.

    python bench/atlas.py PHerc0813 OUT

OUT is the folder made by `sheetwalk make` and `unroll`, or unpacked from the release. Only the patches of this scroll
are fetched, every eighth of their nodes is looked at. Needs `pip install pyarrow`.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from surfaces import THICK, Unrolled, elsewhere

from sheetwalk import volumes
from sheetwalk.inputs import facts
from sheetwalk.unroll import FOLDER

FILES = [
    f"https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/main/data/train-{n:05d}-of-00018.parquet"
    for n in range(18)
]
# scrolls whose patches lie in another scan than our windings, and the team's transform from ours to theirs
OTHER = {
    "PHerc0139": "20260102150214-to-20250728140407-r2",
    "PHerc0814": "20260309142202-to-20250804134230-r2",
}
UNKNOWN = {"PHerc1451"}  # here such a transform is missing
EVERY = 8  # nodes of a patch, they are 2 voxels apart
SURE = 80  # percent
SLAB = 500  # slices that are in memory at once


class Remote(io.RawIOBase):
    """A file behind a URL of which only the parts that are asked for are fetched."""

    def __init__(self, url):
        volumes.read_file(volumes.BUCKET + "/none")  # makes the pool of connections
        self.url, self.at = url, 0
        self.size = int(self._get(0, 0).headers["Content-Range"].rsplit("/", 1)[1])

    def _get(self, first, last):
        answer = volumes._pool.request("GET", self.url, headers={"Range": f"bytes={first}-{last}"})
        if answer.status != 206:
            raise OSError(f"HTTP {answer.status} for {self.url}")
        return answer

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.at + size)
        data = self._get(self.at, end - 1).data if end > self.at else b""
        self.at = end
        return data


def patches(name):
    """The nodes z, y, x of every patch of a scroll."""
    import pyarrow.parquet as parquet

    for url in FILES:
        table = parquet.ParquetFile(Remote(url))
        for group in range(table.num_row_groups):
            here = [n == name for n in table.read_row_group(group, columns=["scroll"])["scroll"].to_pylist()]
            if not any(here):
                continue
            rows = table.read_row_group(group, columns=["x", "y", "z"])
            for i in np.flatnonzero(here):
                nodes = np.stack([np.stack(rows[k][i].as_py())[::EVERY, ::EVERY] for k in "zyx"], -1)
                yield nodes[(nodes > 0).all(-1)].astype(float)


def into_ours(name, points):
    """Points of another scan of the same scroll in the frame of our windings."""
    if name not in OTHER:
        return points
    address = f"{volumes.BUCKET}/{name}/transforms/{OTHER[name]}/fit/transform.json"
    matrix = np.array(json.loads(volumes.read_file(address))["transformation_matrix"])  # x y z, from ours to theirs
    fine = (points[:, ::-1] - matrix[:, 3]) @ np.linalg.inv(matrix[:, :3]).T
    return ((fine + 0.5) / 4 - 0.5)[:, ::-1]  # our voxels are four of that scan long


def lookup(folder, points, axis, sense):
    """Of the nearest winding of each point: distance across the sheet, running number and confidence."""
    unrolled = Unrolled(folder / FOLDER, axis, sense)
    away, winding, sure = np.full(len(points), np.inf), np.zeros(len(points)), np.zeros(len(points))
    for low in np.arange(max(points[:, 0].min(), unrolled.z_range[0]), points[:, 0].max() + 1, SLAB):
        here = (points[:, 0] >= low) & (points[:, 0] < low + SLAB)
        if here.any():
            surfaces = unrolled(low - 40, low + SLAB + 40)
            away[here], winding[here], vertex = surfaces.nearest(points[here])
            sure[here] = surfaces.sure[vertex]
    return away, winding, sure


def judge(number, away, winding, where):
    """Which of these points have a winding on their sheet, and which have the one that most of their patch has."""
    on, same = where & (away < THICK), np.zeros(len(number), bool)
    for n in np.unique(number[on]):
        patch = number == n
        same[patch] = np.abs(winding[patch] - np.median(winding[patch & on])) < 0.5
    return on, same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll")
    parser.add_argument("out", type=Path)
    parser.add_argument("--beside", type=Path, help="other windings, see others.py")
    args = parser.parse_args()

    if args.scroll in UNKNOWN:
        print(f"{args.scroll}: its patches lie in another scan than our windings, and no way between them is known")
        return
    found = list(patches(args.scroll))
    if not found:
        print(f"{args.scroll}: no patches")
        return
    points, number = into_ours(args.scroll, np.concatenate(found)), np.repeat(np.arange(len(found)), [*map(len, found)])
    axis, sense = volumes.Axis.read(args.out / "umbilicus.json"), facts(args.out)["spiral_outward_sense"]
    print(f"{args.scroll}: {len(found)} patches, {len(points)} points")
    for name, places in (("", points), ("by chance", elsewhere(points, number))):
        away, winding, sure = lookup(args.out, places, axis, sense)
        on, same = judge(number, away, winding, True)
        firm = on & (sure >= SURE)
        print(name)
        print(f"  {on.mean():.1%} have a winding within {THICK:.0f} voxels, {np.isfinite(away).mean():.1%} within 20")
        print(f"  {same[on].mean():.1%} of these have the winding of their patch")
        print(f"  {same[firm].mean():.1%} where the confidence is {SURE} % or more, {firm.sum() / on.sum():.1%}")
    if args.beside:
        both = np.isfinite(lookup(args.out, points, axis, sense)[0]) & np.isfinite(
            lookup(args.beside, points, axis, sense)[0]
        )
        print(
            f"where both have a winding within 20 voxels: {len(np.unique(number[both]))} patches, {both.sum()} points"
        )
        points, number = points[both], number[both]
        for name, folder in (("ours", args.out), ("theirs", args.beside)):
            for places, how in ((points, name), (elsewhere(points, number), "  by chance")):
                on, same = judge(number, *lookup(folder, places, axis, sense)[:2], True)
                print(f"  {how:12s} {on.mean():.1%} within 4 voxels, {same[on].mean():.1%} of these on one winding")


if __name__ == "__main__":
    main()
