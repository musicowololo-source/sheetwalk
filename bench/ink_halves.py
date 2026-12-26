"""Do the lines that stand in one half of a winding foretell those of the other half? A test that needs no letter.

    sheetwalk read SCROLL OUT --windings N N --ink --control
    python bench/ink_halves.py OUT N [N ...] [--from MM] [--to MM] [--wide MM]

Windings that `read --join` has joined to one strip are judged as one: 36-49 is the strip of windings 36 to 49.

In the upper half alone we look for places where the ink repeats along straight lines, as ink_rows.py --across does, and
keep place, slope and distance of those that give more than the same place ever does by chance. Then we ask how strongly
the ink of the lower half rises and falls with these very lines, height by height, and the other way round. So nothing
that is told here has chosen itself. The control, for which the detector saw the layers in reverse order, is asked at
the places, slopes and distances of the ink.

Told is by how much the share of dark papyrus rises and falls, in percentage points from the middle of a line to the gap
beside it, in a window about 2 cm high that slides down, as the mean of all places, and the standard error of this mean.
"""

import argparse
from pathlib import Path

import ink_rows
import numpy as np
from scipy.ndimage import gaussian_filter1d

COARSE, WINDOW = 4.0, 5.0  # mm: what changes more slowly than lines do is taken away; the spread of the window


def swing(ink, papyrus, place, wide):
    """How strongly the ink rises and falls with the lines of one place, at every height. NaN where papyrus lacks."""
    left, _, distance, slope, _ = place
    mm = ink_rows.MM
    left, wide = round(left / mm), round(wide / mm)
    ink, papyrus = ink[:, left : left + wide], papyrus[:, left : left + wide]
    near = lambda line, spread: gaussian_filter1d(line * 1.0, spread / mm)
    at = np.arange(len(ink))[:, None] - np.rint(slope * (np.arange(wide) - wide / 2)).astype(int)
    there, at = (at >= 0) & (at < len(ink)), at.clip(0, len(ink) - 1)
    there &= np.take_along_axis(papyrus, at, 0)
    count = there.sum(1)
    good = count > wide / 2
    line = np.where(there, np.take_along_axis(ink, at, 0), 0).sum(1) / np.maximum(count, 1) * good
    line = np.where(good, line - near(line, COARSE) / np.maximum(near(good, COARSE), 1e-3), 0)
    wave = line * np.exp(-2j * np.pi * np.arange(len(line)) * mm / distance)
    much = near(good, WINDOW)
    strength = 2 * np.abs(near(wave.real, WINDOW) + 1j * near(wave.imag, WINDOW)) / np.maximum(much, 1e-3)
    return np.where(much < 0.5, np.nan, strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder in which `sheetwalk read` has worked")
    parser.add_argument("windings", nargs="+", help="numbers, or 36-49 for the strip that `read --join` made of these")
    parser.add_argument("--from", type=float, default=8, dest="begin", help="mm from the upper edge (default: 8)")
    parser.add_argument("--to", type=float, default=166, help="mm from the upper edge (default: 166)")
    parser.add_argument("--wide", type=float, default=40, help="mm: how wide the pieces are (default: 40)")
    args = parser.parse_args()
    half = (args.begin + args.to) / 2
    for title in args.windings:
        files = "-".join(f"w{int(number):03d}" for number in title.split("-"))
        name = lambda what: args.out / "read" / f"{files}_{what}.png"
        papyrus, ink_rows.MM = ink_rows.small(name("papyrus"))
        papyrus, pixel = papyrus > 0, ink_rows.MM
        pictures = {what: 1 - ink_rows.small(name(what))[0] / 255 for what in ("ink", "control") if name(what).exists()}
        chosen, tried = [], []
        for begin, end in ((args.begin, half), (half, args.to)):
            rows = slice(int(begin / pixel), int(end / pixel))
            found = ink_rows.across(ink_rows.pieces(pictures["ink"], papyrus, rows, args.wide))[0]
            chosen.append([place for place in found if place[1] > place[-1]])
            tried.append(len(found))
        print(
            f"winding {title}: lines beyond chance at {len(chosen[0])} of {tried[0]} places of the upper half and at "
            f"{len(chosen[1])} of {tried[1]} of the lower half\n   cm from the upper edge | places | "
            + " | ".join(ink_rows.SHOWN[what] for what in pictures)
        )
        told = {what: [] for what in pictures}
        for what, ink in pictures.items():
            for places in chosen:
                told[what].append(np.array([swing(ink, papyrus, place, args.wide) for place in places]))
        for y in range(5, int(len(papyrus) * pixel), 5):
            line, words = int(y / pixel), []
            for upper, lower in told.values():  # what the upper half has chosen is asked below, and the other way round
                values = (lower if y < half else upper)[:, line] if len(lower if y < half else upper) else np.zeros(0)
                values = 100 * values[np.isfinite(values)]
                spread = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
                words.append(f"{values.mean():4.1f} +- {spread:.1f}" if len(values) else "      -    ")
            print(f"   {y / 10:22.1f} | {len(values):6d} | " + " | ".join(words))


if __name__ == "__main__":
    main()
