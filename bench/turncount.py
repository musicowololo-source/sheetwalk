"""Write the turns that turncount has published as if sheetwalk had made them, so that they can be judged like ours.

    python bench/turncount.py PHercParis4 OUT THEIRS
    python bench/surfaces.py PHercParis4 OUT --people --also turncount=THEIRS/windings
    python bench/certify.py rows PHercParis4 THEIRS

[turncount](https://github.com/YKZidan/turncount) by Youssef Zidan numbers the turns of whole scrolls, too, and has
published PHerc. Paris 4 and PHerc. 0125 in the scans in which ours lie. (Its part of PHerc. 0139 lies in another scan,
so it cannot be judged like this.) A turn is cut into slabs of 1,200 slices there. This puts them one below the other,
with the trust in place of our confidence, and changes no point. OUT is the folder of the same scroll that sheetwalk has
made, its axis and sense are copied. Downloads 0.1 to 0.3 GB.
"""

import io
import json
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from itertools import count, takewhile
from pathlib import Path

import numpy as np
from PIL import Image

from sheetwalk import volumes
from sheetwalk.inputs import write_surface
from sheetwalk.unroll import FOLDER

THEIRS = "https://raw.githubusercontent.com/YKZidan/turncount/07c2a2f99680a8c97497893c5d27d7280d7303b4"
STEP = 20  # voxels between their points


def stacked(slabs):
    """The slabs of one turn, points and trust, as one grid with an empty row between two slabs.

    A slab is lengthened by a row at both ends, straight on, and only for `surfaces.py`: it drops every point beside an
    empty one because the way across the sheet is not known there, and so it drops these rows and keeps the points.
    """
    wide = max(points.shape[1] for points, _ in slabs)
    rows = []
    for points, trust in slabs:
        if len(points) > 1:
            points = np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
            trust = np.pad(trust, ((1, 1), (0, 0)))
        room = (0, wide - points.shape[1])
        rows.append((np.pad(points, ((0, 1), room, (0, 0)), constant_values=np.nan), np.pad(trust, ((0, 1), room))))
    return [np.concatenate(part) for part in zip(*rows)]


def main(scroll, out, theirs):
    theirs.mkdir(parents=True, exist_ok=True)
    for file in ("umbilicus.json", "spiral-inputs.json"):
        shutil.copy(out / file, theirs / file)
    parts = (volumes.read_file(f"{THEIRS}/{scroll}-surfaces.zip.part{k:02d}") for k in count())
    archive = zipfile.ZipFile(io.BytesIO(b"".join(takewhile(lambda part: part is not None, parts))))
    turns = defaultdict(list)
    for name in sorted(archive.namelist()):
        if found := re.search(r"_w(\d+)/x\.tif$", name):
            turns[int(found[1])].append(name.rsplit("/", 1)[0])
    ours = json.loads((out / "spiral-inputs.json").read_text())["volume_uuid"]
    scan = json.loads(archive.read(f"{turns[min(turns)][0]}/meta.json"))["coordinates"]["volume_uuid"]
    if scan != ours:
        sys.exit(f"these turns lie in the scan {scan}, the windings in {out} in the scan {ours}")

    def image(name):
        return np.asarray(Image.open(io.BytesIO(archive.read(name))))

    for number, slabs in turns.items():
        grids = []
        for slab in slabs:
            points = np.stack([image(f"{slab}/{c}.tif") for c in "zyx"], -1).astype(float)
            points[(points <= 0).any(-1)] = np.nan
            grids.append((points, image(f"{slab}/trust.tif")))
        points, trust = stacked(grids)
        percent = np.round(trust / 2.55).astype(np.uint8)
        name = f"w{number + 1:03d}"  # theirs begin at 0
        write_surface(theirs / FOLDER / name, points, f"{scroll}_{name}", STEP, confidence=percent)
    print(len(turns), "turns")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
