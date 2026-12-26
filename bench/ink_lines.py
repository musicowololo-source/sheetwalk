"""The clearest single lines of a reading, found by a rule and not by eye, beside the clearest ones of its control.

    sheetwalk read SCROLL OUT --windings N N --ink --control
    python bench/ink_lines.py OUT N [N ...] [--picture FILE]

A line of a text is a band of ink with bare papyrus above and below it. The rule lays, at every place and at every slope
from 14 mm down to 14 mm up in 10 cm, a band 30 mm long and 2.6 mm high on the picture of the ink, and asks how dark it is
and how dark the 1.3 mm above and the 1.3 mm below it are, from 0, bare, to 1, black. The score is the first times 1 minus
2.5 times the second: a long patch scores little, and so does a single dark one. Of the band 85 % has to be papyrus, of
what lies above and below it 80 %. The best places of every winding count, twelve at most; any two of them lie 3.5 mm
apart in height or 22 mm sideways.

The same rule is given the control, for which the detector saw the layers in reverse order. What counts is how many of the
places in the ink score more than the best one in all the controls. --picture draws the best of both side by side.
"""

import argparse
from pathlib import Path

import numpy as np
from ink_rows import SHOWN, small
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates, uniform_filter

COARSE = 4  # so many pixels of `small` make one
LONG, HIGH, RIM = 30.0, 2.6, 1.3  # mm
SLOPES = np.arange(-0.14, 0.1401, 0.02)
BAND, AROUND, BARE = 0.85, 0.8, 2.5
APART = 3.5, 22.0  # mm, up and down and sideways
MOST = 12
SHOW = 40.0, 7.0  # mm of papyrus in every piece of the picture
WIDTH, GAP, LEFT, TOP, GREY = 2000, 30, 118, 44, 219


def coarse(picture):
    height, width = (n // COARSE for n in picture.shape)
    return picture[: height * COARSE, : width * COARSE].reshape(height, COARSE, width, COARSE).mean((1, 3))


def scores(ink, papyrus, mm):
    """For every place the best score of a band whose middle lies there, and the slope of this band."""
    height, width = ink.shape
    wide, high, rim = round(LONG / mm) | 1, round(HIGH / mm) | 1, round(RIM / mm)
    spare = int(SLOPES[-1] * width) + high  # what leaves the picture above or below on a slope is not lost
    ink, papyrus = (np.pad(a, ((spare, spare), (0, 0))) for a in (np.where(papyrus > 0, ink, 0), papyrus))
    across, rows = np.arange(width), np.arange(len(ink))[:, None]
    best, lean = np.zeros(ink.shape), np.zeros(ink.shape)
    total = lambda a, high: uniform_filter(a, (high, wide), mode="constant") * high * wide
    for slope in SLOPES:
        at = (rows + np.rint(slope * (across - width / 2)).astype(int)).clip(0, len(ink) - 1)
        dark, there = ink[at, across], papyrus[at, across]
        band, there_band = total(dark, high), total(there, high)
        around, there_around = total(dark, high + 2 * rim) - band, total(there, high + 2 * rim) - there_band
        good = (there_band > BAND * wide * high) & (there_around > AROUND * wide * 2 * rim)
        bare = np.clip(1 - BARE * around / np.maximum(there_around, 1), 0, 1)
        score = np.zeros(ink.shape)
        score[at, np.broadcast_to(across, at.shape)] = np.where(good, band / np.maximum(there_band, 1) * bare, 0)
        lean[score > best] = slope
        best = np.maximum(best, score)
    return best[spare : spare + height], lean[spare : spare + height]


def clearest(ink, papyrus, mm):
    """The best places: score, mm from the left and from the upper edge, slope."""
    (score, lean), found = scores(ink, papyrus, mm), []
    tall, wide = (int(a / mm) for a in APART)
    while len(found) < MOST and score.max() > 0:
        y, x = np.unravel_index(score.argmax(), score.shape)
        found.append((score[y, x], x * mm, y * mm, lean[y, x]))
        score[max(y - tall, 0) : y + tall, max(x - wide, 0) : x + wide] = 0
    return found


def piece(ink, papyrus, mm, place, size):
    """The ink around such a place, turned until its line lies level; grey where there is no papyrus."""
    _, x, y, slope = place
    right, down = (np.arange(n) - n / 2 for n in size)
    right, down = np.meshgrid(right * SHOW[0] / size[0], down * SHOW[1] / size[1])
    right, down = right / np.hypot(1, slope), down / np.hypot(1, slope)
    at = np.stack([y + slope * right + down, x + right - slope * down]) / mm
    there = map_coordinates(papyrus.astype(np.float32), at, order=1) > 0.5
    return np.where(there, 255 * (1 - map_coordinates(ink, at, order=1).clip(0, 1)), GREY).astype(np.uint8)


def draw(found, load, count):
    """The best of the ink on the left, the best of the control on the right. load(winding, what): ink, papyrus, mm"""
    scale = (WIDTH - GAP - 2 * LEFT) / 2 / SHOW[0]
    size = [round(a * scale) for a in SHOW]
    sheet = Image.new("RGB", (WIDTH, TOP + count * (size[1] + 14) + 34), "white")
    pen, font = ImageDraw.Draw(sheet), lambda n: ImageFont.load_default(n)
    for side, what in enumerate(("ink", "control")):
        left = LEFT + side * (LEFT + size[0] + GAP)
        pen.text((left, 32), SHOWN[what], (26, 29, 33), font(25), "ls")
        chosen = list(enumerate(sorted(found[what], reverse=True)[:count]))
        for winding in sorted({place[-1] for _, place in chosen}):
            picture = load(winding, what)
            for i, place in chosen:
                if place[-1] == winding:
                    top = TOP + i * (size[1] + 14)
                    sheet.paste(Image.fromarray(piece(*picture, place[:4], size)), (left, top))
                    pen.rectangle([left - 1, top - 1, left + size[0], top + size[1]], outline=(205, 209, 215))
                    pen.text((left - 12, top + size[1] / 2 - 4), f"{place[0]:.2f}", (26, 29, 33), font(23), "rs")
                    pen.text((left - 12, top + size[1] / 2 + 22), f"winding {winding}", (95, 102, 112), font(17), "rs")
    pen.rectangle([LEFT, sheet.height - 22, LEFT + 10 * scale, sheet.height - 17], fill=(26, 29, 33))
    pen.text((LEFT + 10 * scale + 12, sheet.height - 12), "1 cm", (26, 29, 33), font(20), "ls")
    return sheet


def tell(found, windings):
    """How many of the places in the ink score more than the best one in the controls."""
    most, place = max(p[0] for p in found["control"]), max(found["control"])
    above = [p for p in found["ink"] if p[0] > most]
    print(f"best of all controls: {most:.3f}, on winding {place[-1]}")
    print(f"{len(above)} of the {len(found['ink'])} places in the ink score more, on every winding:", end=" ")
    print(", ".join(f"{w}: {sum(p[-1] == w for p in above)}" for w in windings))
    for score, x, y, slope, winding in sorted(above, reverse=True):
        print(
            f"   {score:.3f} winding {winding}, {x / 10:4.1f} cm from the left and {y / 10:4.1f} cm from the upper edge, "
            f"rising {round(-100 * slope):3d} mm in 10 cm"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder in which `sheetwalk read` has worked")
    parser.add_argument("windings", nargs="+", type=int)
    parser.add_argument("--picture", type=Path, help="draw the best of the ink and of the control into this file")
    parser.add_argument("--count", type=int, default=MOST, help=f"so many of each (default: {MOST})")
    args = parser.parse_args()

    def load(winding, what):
        (ink, mm), (papyrus, _) = (small(args.out / "read" / f"w{winding:03d}_{n}.png") for n in (what, "papyrus"))
        return 1 - ink / 255, papyrus > 0, mm

    found = {what: [] for what in SHOWN}
    for winding in args.windings:
        for what, places in found.items():
            ink, papyrus, mm = load(winding, what)
            places += [(*p, winding) for p in clearest(coarse(ink), coarse(papyrus), mm * COARSE)]
    tell(found, args.windings)
    if args.picture:
        draw(found, load, args.count).save(args.picture, quality=90)


if __name__ == "__main__":
    main()
