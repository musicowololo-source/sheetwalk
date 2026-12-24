"""Write windings that someone else has made as if sheetwalk had made them, so that they can be judged like ours.

    python bench/others.py OUT THEIRS
    python bench/atlas.py PHerc0814 OUT --beside THEIRS

GreenTomato5 has published the complete windings of three scrolls, two of them from our list, on
https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes. They lie in other scans than ours. For
PHerc. 814 the team has published the way from one scan to the other, so this takes them along it, every fourth node.
OUT is the folder of PHerc. 814 that sheetwalk has made, its axis and sense are copied. Needs `pip install tifffile`.
"""

import io
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from atlas import into_ours

from sheetwalk import volumes
from sheetwalk.inputs import write_surface
from sheetwalk.unroll import FOLDER

THEIRS = "https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes/resolve/main/PHerc0814_b1"
EVERY = 4  # nodes, they are 4 voxels apart
STEP = 4 * EVERY * 9.362 / 9.596  # the same in our voxels


def main(out, theirs):
    for file in ("umbilicus.json", "spiral-inputs.json"):
        theirs.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / file, theirs / file)

    def take(line):
        order, _, name = line.split(",")[:3]
        mesh = [tifffile.imread(io.BytesIO(volumes.read_file(f"{THEIRS}/{name}/{c}.tif"))) for c in "zyx"]
        mesh = np.stack(mesh, -1)[::EVERY, ::-EVERY].astype(float)  # their columns run inward
        there = (mesh > 0).all(-1)
        mesh[there] = into_ours("PHerc0814", mesh[there])
        mesh[~there] = np.nan
        number = f"w{int(order) + 1:03d}"
        write_surface(theirs / FOLDER / number, mesh, number, STEP)

    lines = volumes.read_file(f"{THEIRS}/windings.csv").decode().split("\n")[1:]
    with ThreadPoolExecutor(3) as pool:
        print(len(list(pool.map(take, filter(str.strip, lines)))), "windings")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
