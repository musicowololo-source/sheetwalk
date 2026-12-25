"""Rows of numbered points for the spiral fit on which two programs agree, step by step.

    python bench/turncount.py PHerc0125 OUT THEIRS
    sheetwalk certify PHerc0125 THEIRS
    python bench/agreed_rows.py OUT THEIRS FILE

OUT is the folder of a scroll as sheetwalk has made it, with its certificate, THEIRS the windings of another program in
the same form. The rows are those of OUT/certified_windings.json, in which every step from one winding to the next is
certified, and they are cut where the other program does not say the same. A step stays if

- a winding of THEIRS lies within 4 voxels of both its points,
- and THEIRS counts as many windings from the one to the other as we do,
- and the certificate of THEIRS confirms the step.

What is left are rows of three points or more, written to FILE in the format of `relative_windings.json`, that is of the
rows that people click for the fit: only the differences within a row count. On PHerc. Paris 4, where people have
counted, pairs of places for which all this holds have the right number in 99.9 % (agree.py).
"""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from surfaces import THICK, Unrolled, look

from sheetwalk import certify, rows
from sheetwalk.inputs import facts
from sheetwalk.unroll import FOLDER
from sheetwalk.volumes import Axis


def main(out, theirs, file):
    read = json.loads((out / "certified_windings.json").read_text())["collections"].values()
    names = [row["name"] for row in read]
    count = [len(row["points"]) for row in read]
    points = np.array([p["p"][::-1] for row in read for p in row["points"].values()])
    number = np.array([p["wind_a"] for row in read for p in row["points"].values()]).astype(int)
    row = np.repeat(np.arange(len(count)), count)

    windings = Unrolled(theirs / FOLDER, Axis.read(theirs / "umbilicus.json"), facts(theirs)["spiral_outward_sense"])
    windings.sure = {
        n: tifffile.memmap(theirs / FOLDER / f"w{n:03d}/certificate.tif", mode="r") for n in windings.images
    }
    across, running, certificate = look(windings, points)

    near = across < THICK
    step = near[:-1] & near[1:] & (np.diff(row) == 0)
    same = step & (np.round(np.diff(running)) == np.diff(number))
    sure = same & (certificate[:-1] >= certify.CERTIFIED) & (certificate[:-1] != certify.UNKNOWN)

    def kept():
        parts = [
            k for k in np.split(np.arange(len(points)), np.flatnonzero(~sure) + 1) if len(k) >= certify.SHORTEST_ROW
        ]
        for part, k in enumerate(parts):
            yield f"{names[row[k[0]]]}_{part}", points[k], number[k]

    written = rows.write(kept(), file)
    steps = (np.diff(row) == 0).sum()
    print(f"{len(count)} rows of ours with {len(points)} points and {steps} certified steps")
    print(
        f"  both points on a winding of theirs {step.sum() / steps:.1%}, of these as many windings between them "
        f"{same.sum() / step.sum():.1%}, and certified on theirs, too {sure.sum() / step.sum():.1%}"
    )
    print("written: {} rows with {} points".format(*written))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
