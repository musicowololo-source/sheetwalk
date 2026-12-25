"""Draw one place of a scroll three times: on our winding laid flat, and in cross-section for us and for HerculeX.

    python bench/one_place.py KEPT.npz OUT PICTURE

KEPT.npz is written by herculex.py with --keep, and holds the place: the slice through which most of the drawn
patches of ATLAS-15k pass, and in it the square of 640 voxels that holds nodes of the most patches. OUT is the
folder of our windings of the same scroll. Nothing here is chosen by eye. Middle and right: the scan in this
square, with the lines in which the surfaces of sheetwalk and of HerculeX pass through the slice, and as white dots
the nodes of the patches within one voxel of it. Left: the winding that passes nearest to the middle of the square,
laid flat, 640 voxels of it around that place, the way it is read. It is the thick line in the middle picture, and
the dashed line is the height of the slice.
"""

import argparse
from pathlib import Path

import numpy as np
from herculex import WINDOW
from PIL import Image, ImageDraw, ImageFont

from sheetwalk import layers, reading, view, volumes
from sheetwalk.inputs import facts, read_surface
from sheetwalk.unroll import FOLDER, normals

SCALE, FINE, GAP = 1.2, 3, 16  # pixels per voxel, how much larger the lines are drawn first, pixels between pictures
COLOURS = [(255, 170, 40), (60, 200, 255), (120, 235, 110), (255, 105, 180), (250, 235, 80), (170, 140, 255)]
PIECE = 512  # points of the strip of HerculeX that have one colour
DOTS = 6  # voxels between two dots
DASH, LETTERS = 24, 34  # pixels
SIDE = round(WINDOW * SCALE)


def cross_section(grey, corner, lines, dots, colour, thick=None):
    """The scan with the lines of one method and the dots. thick: the label of the lines that stand out."""
    size = SIDE * FINE
    image = Image.fromarray(grey).resize((size, size), Image.Resampling.BICUBIC).convert("RGB")
    draw = ImageDraw.Draw(image)
    place = lambda y, x: tuple((np.array([x, y]) - corner[::-1] + 0.5) * SCALE * FINE)
    for y0, x0, y1, x1, label in lines:
        wide = 4 * FINE if label == thick else FINE + 1
        draw.line([place(y0, x0), place(y1, x1)], fill=colour(label), width=wide)
    for y, x in dots:
        x, y = place(y, x)
        draw.ellipse([x - 1.1 * FINE, y - 1.1 * FINE, x + 1.1 * FINE, y + 1.1 * FINE], fill=(255, 255, 255))
    return image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)


def laid_flat(scroll, points, step, place, sense, colour):
    """The scan on a winding around the point nearest to `place`, with a dashed line at the height of it."""
    r, c = np.unravel_index(np.nanargmin(np.linalg.norm(points - place, axis=-1)), points.shape[:2])
    more = int(np.ceil(WINDOW / step))  # points: so that no part of the picture lies outside of the grid
    points = np.pad(points, ((more, more), (more, more), (0, 0)), constant_values=np.nan)
    rows, columns = ((k + more) * step * SCALE + np.arange(SIDE) - SIDE / 2 for k in (r, c))
    fine = layers.finer(points, step * SCALE, rows, columns)
    papyrus = layers.sample(fine, normals(fine, sense), layers.Chunks(view.scan(scroll)), [0.0])[0]
    papyrus, above = (reading.upright(image, sense) for image in (papyrus, fine[..., 0] - place[0]))
    image = Image.fromarray(np.where(np.isfinite(above), view.grey(papyrus), 255).astype(np.uint8)).convert("RGB")
    draw, known = ImageDraw.Draw(image), np.isfinite(above).any(0)
    line = [(x, int(np.nanargmin(np.abs(above[:, x])))) for x in np.flatnonzero(known)]
    dashes = [line[k : k + DASH] for k in range(0, len(line), 2 * DASH)]
    for ink, wide in (((0, 0, 0), 11), (colour, 6)):
        for dash in dashes:
            draw.line(dash, fill=ink, width=wide)
    return image


def write(image, text, millimetre):
    """A title at the top, and a scale at the bottom."""
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=LETTERS)
    low = SIDE - LETTERS - 18
    for words, at, bar in ((text, (12, 8), 0), ("1 mm", (12, low), millimetre)):
        left, top, right, bottom = draw.textbbox(at, words, font=font)
        draw.rectangle([left - 12, top - 8, right + 10 + (bar and bar + 16), bottom + 10], fill=(0, 0, 0))
        draw.text(at, words, font=font, fill=(255, 255, 255))
        if bar:
            draw.rectangle([right + 14, bottom - 14, right + 14 + bar, bottom - 7], fill=(255, 255, 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kept", type=Path, help="the .npz file written by herculex.py")
    parser.add_argument("out", type=Path, help="folder of our windings with the files of the count")
    parser.add_argument("picture", type=Path)
    args = parser.parse_args()
    kept, scroll = np.load(args.kept), volumes.Scroll.named(facts(args.out)["name"])
    height, *corner = (int(k) for k in kept["section"])
    corner = np.array(corner)
    middle, lines = corner + WINDOW / 2, kept["sheetwalk"]
    nearest = lines[np.linalg.norm((lines[:, :2] + lines[:, 2:4]) / 2 - middle, axis=1).argmin()]
    place, number = np.array([height, *(nearest[:2] + nearest[2:4]) / 2]), int(nearest[4])

    ours, theirs = (lambda n: COLOURS[int(n) % len(COLOURS)]), (lambda c: COLOURS[int(c) // PIECE % len(COLOURS)])
    points, step = read_surface(args.out / FOLDER / f"w{number:03d}")
    pictures = [laid_flat(scroll, points, step, place, facts(args.out)["spiral_outward_sense"], ours(number))]
    dots = kept["dots"][(np.abs(kept["dots"][:, 1:] - middle) < WINDOW / 2).all(1)]
    patches = len(np.unique(dots[:, 0]))
    dots = dots[np.unique((dots // [1, DOTS, DOTS]).astype(int), axis=0, return_index=True)[1], 1:]
    (top, left), size = corner, WINDOW
    grey = view.grey(view.read_plane(view.scan(scroll), height, top, top + size, left, left + size))
    grey = (grey * 0.65).astype(np.uint8)  # darker, so that the lines stand out
    pictures.append(cross_section(grey, corner, lines, dots, ours, number))
    pictures.append(cross_section(grey, corner, kept["HerculeX"], dots, theirs))

    titles = f"sheetwalk, winding {number}, laid flat", f"sheetwalk, cut at z = {height:,d}", "HerculeX, the same cut"
    for picture, title in zip(pictures, titles):
        write(picture, title, 1000 / scroll.facts["voxel_size_um"] * SCALE)
    whole = Image.new("RGB", (3 * SIDE + 2 * GAP, SIDE), "white")
    for k, picture in enumerate(pictures):
        whole.paste(picture, (k * (SIDE + GAP), 0))
    whole.save(args.picture, quality=85, optimize=True)
    print(f"{scroll.name}, z = {height}, y {top}, x {left}: winding {number}, {patches} patches, {len(dots)} dots")


if __name__ == "__main__":
    main()
