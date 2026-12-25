"""Let VC3D's own renderer draw a winding, and compare that with the scan as sheetwalk reads it at the same points.

    python bench/vc3d.py PHerc0332 PHerc0332/windings/w035 --renderer ./vc_render_tifxyz

.github/workflows/vc3d.yml does it with the ready-made VC3D of the Vesuvius Challenge team. Beside sheetwalk it needs
the package imagecodecs, because VC3D packs its pictures.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from sheetwalk.layers import Chunks, finer, sample
from sheetwalk.unroll import normals
from sheetwalk.view import address, scan
from sheetwalk.volumes import Scroll

SIDE = 5000  # pixels in the middle of a winding that are drawn at most
SHIFTS = range(-3, 4)  # pixels; the two could begin at different corners of a voxel
ASIDE = 40  # this far apart they show different places of the papyrus: the control


def alike(ours, theirs, down=0, right=0):
    """The correlation of two pictures where both have papyrus, the second moved by some pixels."""
    height, width = ours.shape[0] - abs(down), ours.shape[1] - abs(right)
    a = ours[max(-down, 0) :, max(-right, 0) :][:height, :width]
    b = theirs[max(down, 0) :, max(right, 0) :][:height, :width]
    both = (a > 0) & (b > 0)
    return float(np.corrcoef(a[both], b[both])[0, 1])


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("scroll")
    args.add_argument("winding", type=Path)
    args.add_argument("--renderer", default="vc_render_tifxyz")
    args = args.parse_args()

    scroll = Scroll.named(args.scroll)
    points = np.stack([tifffile.imread(args.winding / f"{axis}.tif") for axis in "zyx"], -1).astype(float)
    points[~(points > 0).all(-1)] = np.nan
    step = round(1 / json.loads((args.winding / "meta.json").read_text())["scale"][0])
    size = [n * step for n in points.shape[:2]]
    drawn = [min(n, SIDE) for n in size]
    top, left = ((n - d) // 2 for n, d in zip(size, drawn))

    root, level = scroll.facts["ct"].rsplit("/", 1)
    volume = address(root) + (f"#vc-base-scale={level}" if int(level) else "")
    with tempfile.TemporaryDirectory() as folder:
        command = f"{args.renderer} -s {args.winding} --scale 1 -g 0 --tif-output {folder}/drawn -v {volume}".split()
        command += f"--crop-x {left} --crop-y {top} --crop-width {drawn[1]} --crop-height {drawn[0]}".split()
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True)
        files = sorted(Path(folder).rglob("*.tif*"))
        print(*(file.relative_to(folder) for file in files))
        theirs = tifffile.imread(files[0])
    fine = finer(points, step, *(np.arange(a, a + d) for a, d in zip((top, left), drawn)))
    ours = sample(fine, normals(fine, 1), Chunks(scan(scroll)), [0.0])[0]
    print(f"{theirs.shape} {theirs.dtype}, here {ours.shape}")
    both = tuple(slice(min(n)) for n in zip(ours.shape, theirs.shape))
    ours, theirs = ours[both].astype(np.float32), theirs[both].astype(np.float32)
    tried = {(down, right): alike(ours, theirs, down, right) for down in SHIFTS for right in SHIFTS}
    best = max(tried, key=tried.get)
    aside = max(alike(ours, theirs, *shift) for shift in ((ASIDE, 0), (0, ASIDE), (-ASIDE, 0), (0, -ASIDE)))
    print(
        f"{args.scroll} {args.winding.name}: VC3D draws {theirs.shape[0]} x {theirs.shape[1]} pixels, papyrus on "
        f"{(theirs > 0).mean():.1%} of them, sheetwalk on {(ours > 0).mean():.1%}; the pictures correlate by "
        f"{tried[best]:.3f} at a shift of {best[0]}, {best[1]} pixels, by {aside:.3f} at most {ASIDE} pixels aside"
    )


if __name__ == "__main__":
    main()
