"""Draw the published spiral fit and the unrolled windings on the scan, side by side.

    python bench/picture.py OUT PICTURE --z 15552
    python bench/picture.py OUT PICTURE --z 15552 --also FIT/meshes/fitted

Left the scan, then the fit ("generation 19" of PHerc. Paris 4), the surfaces in the folders after
--also, and right the windings in OUT. The places are not chosen by hand: they lie in fixed
directions from the axis, in the middle between it and the edge. A line has to follow one light
sheet, and no sheet should be without one. The colours tell the number of a winding. Not everyone
begins to count at the same sheet, so each has the shift that makes most of its numbers agree with
those of OUT.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from rows import Fit
from scipy.spatial import cKDTree

from sheetwalk import view, volumes
from sheetwalk.inputs import read_surface
from sheetwalk.unroll import FOLDER

SIZE, ZOOM, GAP = 240, 3, 12  # voxels, pixels per voxel, pixels between the pictures


def lines_of_fit(fit, z):
    """Where the windings of the fit cross a slice: for each its points y, x, and its number."""
    points, winding = fit.mesh
    line, number = view.outline(np.where((winding > 0)[..., None], points, np.nan), z), winding.max(0)
    return [np.where((number == n)[:, None], line, np.nan) for n in np.unique(number[number > 0])], np.unique(
        number[number > 0]
    )


def lines_of_folder(folder, z):
    """The same for a folder of surfaces w001, w002 ..."""
    places = sorted(folder.glob("w[0-9]*[0-9]"))
    return [view.outline(read_surface(place)[0], z) for place in places], [int(place.name[1:]) for place in places]


def shifted(lines, numbers, others, their_numbers):
    """`numbers` with the shift that agrees best with the lines `others` in the same place."""
    points, theirs = np.concatenate(lines), np.concatenate(others)
    known, there = np.isfinite(points[:, 0]), np.isfinite(theirs[:, 0])
    distance, i = cKDTree(theirs[there]).query(points[known])
    number, their_number = (
        np.repeat(numbers, [len(line) for line in lines]),
        np.repeat(their_numbers, [len(line) for line in others]),
    )
    shift, count = np.unique((their_number[there][i] - number[known])[distance < 4], return_counts=True)
    return np.add(numbers, shift[count.argmax()])


def draw_lines(picture, corner, lines, numbers):
    draw, wide = ImageDraw.Draw(picture), SIZE * ZOOM
    for line, number in zip(lines, numbers):
        at = (line - corner) * ZOOM
        near = (np.abs(at - wide / 2) < wide).all(1)
        for a, b in zip(at[:-1][near[:-1] & near[1:]], at[1:][near[:-1] & near[1:]]):
            draw.line([a[1], a[0], b[1], b[0]], fill=view.COLOURS[number % len(view.COLOURS)], width=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "out", type=Path, help="folder of PHerc. Paris 4 made by `sheetwalk make` and `sheetwalk unroll`"
    )
    parser.add_argument("picture")
    parser.add_argument("--z", type=int, required=True)
    parser.add_argument("--also", type=Path, nargs="+", default=[], help="more folders of surfaces")
    parser.add_argument("--directions", type=int, nargs="+", default=[45, 135, 225, 315])
    parser.add_argument("--part", type=float, default=0.5, help="of the way from the axis to the edge")
    args = parser.parse_args()
    scroll, z = volumes.Scroll.named("PHercParis4"), args.z
    fit = Fit(scroll.axis, (z - 60, z + 60))
    ours = lines_of_folder(args.out / FOLDER, z)
    columns = [lines_of_fit(fit, z)] + [lines_of_folder(folder, z) for folder in args.also]
    columns = [(lines, shifted(lines, numbers, *ours)) for lines, numbers in columns] + [ours]
    centre, volume = scroll.axis(np.array([float(z)]))[0], view.scan(scroll)
    everything = np.concatenate(ours[0])
    everything = everything[np.isfinite(everything[:, 0])] - centre
    rows = []
    for degrees in args.directions:
        way = np.array([np.sin(np.radians(degrees)), np.cos(np.radians(degrees))])
        side = np.abs(everything @ [way[1], -way[0]]) < 20
        edge = (everything @ way)[side].max()
        y0, x0 = (centre + way * edge * args.part - SIZE / 2).astype(int)
        grey = view.grey(view.read_plane(volume, z, y0, y0 + SIZE, x0, x0 + SIZE))
        plain = Image.fromarray(grey).convert("RGB").resize((SIZE * ZOOM,) * 2, Image.Resampling.BICUBIC)
        pictures = [plain] + [plain.copy() for _ in columns]
        for picture, column in zip(pictures[1:], columns):
            draw_lines(picture, [y0, x0], *column)
        row = Image.new("RGB", (len(pictures) * (SIZE * ZOOM + GAP) - GAP, SIZE * ZOOM + GAP), "white")
        for k, picture in enumerate(pictures):
            row.paste(picture, (k * (SIZE * ZOOM + GAP), 0))
        rows.append(np.asarray(row))
    Image.fromarray(np.concatenate(rows)).save(args.picture, quality=88)


if __name__ == "__main__":
    main()
