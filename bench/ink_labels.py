"""Ink labels to train with, from what the detectors agree on at the seven places of docs/pherc0125.md

    python bench/ink_labels.py [OUT]

For each small surface in docs/browser it writes two pictures in black and white into OUT (docs/labels), one pixel for one
voxel, of the size that VC3D gives the surface when it renders it at scale 1:

    NAME_inklabels.png          white where at least three of the detectors see ink and their controls do not
    NAME_supervision_mask.png   white where that is sure: there, and where none of the detectors sees any

Nobody has drawn these labels by hand: what all the detectors get wrong, they get wrong too. The inks are those of
docs/pherc0125_inks.npz, from 0 to 63 as the pictures of the page show them, from white to black.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

DOCS = Path(__file__).resolve().parents[1] / "docs"
SMALL = 4  # voxels in a pixel of the inks
INK, BARE = 0.5, 0.25  # from white to black
AGREE = 3  # detectors
SPECK = 9  # voxels: what is narrower is no stroke


def finer(picture, first, shape):
    """From small pixels to voxels, by straight lines between their middles. NaN outside of the picture"""
    for axis in (0, 1):
        many = picture.shape[axis]
        at = (np.arange(shape[axis]) - first[axis] - (SMALL - 1) / 2) / SMALL
        low = np.floor(at).astype(int).clip(0, many - 2)
        part = np.expand_dims((at - low).astype(np.float32), 1 - axis)
        part[np.expand_dims((at < -0.5) | (at > many - 0.5), 1 - axis)] = np.nan
        picture = np.take(picture, low, axis) * (1 - part) + np.take(picture, low + 1, axis) * part
    return picture


def labels(inks, controls, there, first, shape):
    """Where there is ink, and where that is sure"""
    votes, bare = np.zeros(shape, np.uint8), np.ones(shape, bool)
    for ink in inks:
        ink = finer(ink, first, shape)
        votes += ink > INK
        bare &= ink < BARE
    read = finer(there.astype(np.float32), first, shape) > 0.99
    ink = (votes >= AGREE) & (finer(np.mean(controls, 0), first, shape) < INK) & read
    ink = maximum_filter(minimum_filter(ink, SPECK), SPECK)
    return ink, ink | (bare & read)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS / "labels"
    out.mkdir(parents=True, exist_ok=True)
    numbers = np.load(DOCS / "pherc0125_inks.npz")
    for key, place in json.loads(str(numbers["places"])).items():
        step = round(1 / json.loads((DOCS / "browser" / place["surface"] / "meta.json").read_text())["scale"][0])
        with Image.open(DOCS / "browser" / place["surface"] / "x.tif") as picture:
            shape = tuple(n * step for n in picture.size[::-1])
        there = np.unpackbits(numbers[f"{key}_there"], 1, place["shape"][1]) > 0
        inks, controls = (
            [
                numbers[f"{key}_{name}"].astype(np.float32) / 63
                for name in place["detectors"]
                if name.endswith("_c") == c
            ]
            for c in (False, True)
        )
        ink, sure = labels(inks, controls, there, place["from_the_surface"], shape)
        for kind, picture in (("inklabels", ink), ("supervision_mask", sure)):
            Image.fromarray(picture).save(out / f"{place['surface']}_{kind}.png", optimize=True)
        print(
            f"{key}: {shape[0]} x {shape[1]} pixels, {len(inks)} detectors, {100 * sure.mean():.0f} % sure,"
            f" {100 * ink.sum() / sure.sum():.0f} % of that ink"
        )


if __name__ == "__main__":
    main()
