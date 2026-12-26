"""Does the ink on a winding stand in lines, as a text does? A test that needs no letter.

    sheetwalk read SCROLL OUT --windings N N --ink --control
    python bench/ink_rows.py OUT N [N ...] [--from MM] [--to MM]

Windings that `read --join` has joined to one strip are judged as one: 36-49 is the strip of windings 36 to 49.

The picture of the ink is cut into upright strips, 3.7 mm wide, side by side, and each is judged alone: at which
distance between 4 and 7 mm does its ink repeat best on the way down? Strips of bare papyrus, or of ink that the
detector only imagines, answer anything. Strips of one column of text give the same answer. What counts is

run       how many neighbouring strips give the same distance, within 0.15 mm, and how long such a run gets by chance:
          in 1,000 trials the strips are cut into blocks of 3 to 5 mm, and these are put in another order, for every
          strip its own. From 6 on it is a column
together  the distance at which all strips repeat best together, and how much of them does. By chance: the same after
          all strips were cut and put together anew in the same way, so that what runs across them, such as a fibre or
          a crack, still does

The same is told of the control, for which the detector saw the layers in reverse order: there should be nothing. Rows
where a strip has less than half its width of papyrus do not count, nor strips with less than 40 mm of such rows.
--from and --to leave out what lies above and below, in mm from the upper edge of the picture, --least is the papyrus that
a strip needs, and --shift moves all cuts to the right: what is true should not hang on where they are. --pool judges the
strips of all windings together as well, for pieces that are too short to say much alone. By chance: the same after the
rows of every winding were cut and put together anew, each winding's in its own order.

--across WIDE asks more: do straight lines run across a piece that is WIDE mm wide? Its ink is averaged along them, for
every slope from 16 mm down to 16 mm up in 10 cm, and asked at which slope and distance it repeats best. Every piece of
the winding is tried, a quarter of its width further each time. By chance: the most that any of them gives after all
rows were cut and put together anew, everywhere in the same way.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from sheetwalk.reading import PIXEL

MM = 4 * PIXEL / 1000  # so large are the pixels that are judged, or nearly; those of the pictures are 9.4 um or larger
FEW = 4  # every so many rows are enough for the waves
WIDE = 3.745  # mm
FINE, COARSE, MOST = 0.35, 4.0, 2.5  # mm: what is kept is between these; and where it is cut off, in its spread
DISTANCES = np.arange(4.0, 7.005, 0.01)
ALIKE = 0.15  # mm
BLOCKS = 3.0, 5.0  # mm
SLOPES = np.arange(-0.16, 0.1601, 0.02)  # how much a line rises on its way to the right
TRIALS = 1000
SHOWN = dict(ink="ink", control="layers in reverse order")

Image.MAX_IMAGE_PIXELS = None


def small(file):
    """A picture with pixels as large as MM, and how large they are exactly."""
    with Image.open(file) as image:
        pixel = 25.4 / image.info["dpi"][0] if "dpi" in image.info else PIXEL / 1000
        picture = np.asarray(image.convert("L"), np.float32)
    by = max(round(MM / pixel), 1)
    height, width = (n // by for n in picture.shape)
    return picture[: height * by, : width * by].reshape(height, by, width, by).mean((1, 3)), by * pixel


def down(ink, there, least):
    """How much ink each row has: spread 1, 0 where it lacks papyrus. None if too many rows do."""
    count = there.sum(1)
    good = count >= there.shape[1] / 2
    if good.sum() * MM < least:
        return None
    line = np.where(there, ink, 0).sum(1) / np.maximum(count, 1) * good
    smooth = [
        gaussian_filter1d(line, s / MM) / np.maximum(gaussian_filter1d(good * 1.0, s / MM), 1e-3)
        for s in (FINE, COARSE)
    ]
    line = np.where(good, smooth[0] - smooth[1], 0)
    return np.clip(line / (line[good].std() + 1e-9), -MOST, MOST)


def strips(ink, papyrus, rows, least=40.0):
    """For every strip that can be judged its number, and how much ink each of its rows has."""
    wide = round(WIDE / MM)
    places = {k: (rows, slice(k * wide, (k + 1) * wide)) for k in range(ink.shape[1] // wide)}
    found = {k: down(ink[at], papyrus[at], least) for k, at in places.items()}
    return {k: line for k, line in found.items() if line is not None}


def leaning(ink, papyrus, least=40.0):
    """For every slope how much ink the lines have that run across a piece, by their height in its middle, or None."""
    height, width = ink.shape
    found = []
    for slope in SLOPES:
        at = np.arange(height)[:, None] - np.rint(slope * (np.arange(width) - width / 2)).astype(int)
        there, at = (at >= 0) & (at < height), at.clip(0, height - 1)
        found.append(down(np.take_along_axis(ink, at, 0), np.take_along_axis(papyrus, at, 0) & there, least))
    return None if any(line is None for line in found) else np.stack(found)


def pieces(ink, papyrus, rows, wide, least=40.0):
    """Left edge in mm -> what leaning gives, for every piece of this width that can be judged."""
    wide = round(wide / MM)
    places = {left * MM: (rows, slice(left, left + wide)) for left in range(0, ink.shape[1] - wide + 1, wide // 4)}
    found = {left: leaning(ink[at], papyrus[at], least) for left, at in places.items()}
    return {left: lines for left, lines in found.items() if lines is not None}


def waves_of(count):
    """A window over so many rows, and the waves of all distances."""
    return np.hanning(count), np.exp(-2j * np.pi * np.arange(count)[::FEW] * MM / DISTANCES[:, None])


def repeats(lines, waves):
    """For every strip and distance the share of its rows' ups and downs that repeats at this distance."""
    lines = lines[:, ::FEW]
    return np.abs(lines @ waves.T) ** 2 / np.maximum((lines**2).sum(1) * (lines != 0).sum(1) / 2, 1e-9)[:, None]


def longest(numbers, share):
    """The longest run of neighbouring strips whose best distances are alike: its length and its first strip."""
    best, distance = (0, 0), DISTANCES[share.argmax(1)]
    for i in range(len(numbers)):
        for j in range(i, len(numbers)):
            if numbers[j] - numbers[i] != j - i or np.ptp(distance[i : j + 1]) > ALIKE + 1e-9:
                break
            best = max(best, (j - i + 1, -i))
    return best[0], -best[1]


def shuffled(lines, random, together):
    out = np.empty_like(lines)
    for k in range(len(lines)):
        if not (together and k):
            cuts = np.cumsum(random.uniform(*BLOCKS, int(lines.shape[1] * MM / BLOCKS[0]) + 1) / MM).astype(int)
            blocks = np.split(np.arange(lines.shape[1]), cuts[cuts < lines.shape[1]])
            order = np.concatenate([blocks[b] for b in random.permutation(len(blocks))])
        out[k] = lines[k, order]
    return out


def judge(found, shift=0):
    numbers, lines = list(found), np.stack(list(found.values()))
    window, waves = waves_of(lines.shape[1])
    share = repeats(lines * window, waves)
    length, first = longest(numbers, share)
    chance, random = [[], []], np.random.default_rng(0)
    for _ in range(TRIALS):
        chance[0].append(longest(numbers, repeats(shuffled(lines, random, False) * window, waves))[0])
        chance[1].append(repeats(shuffled(lines, random, True) * window, waves).mean(0).max())
    level = lambda values: np.quantile(values, 0.99)
    distance, common = DISTANCES[share.argmax(1)], share.mean(0)
    these, left = slice(first, first + length), numbers[first] * WIDE + shift
    print(
        f"   run: {length} of {len(numbers)} strips, by chance {level(chance[0]):.0f} at most in 99 of 100 trials; "
        f"{left / 10:.1f} to {(left + length * WIDE) / 10:.1f} cm from the left edge, every "
        f"{distance[these].min():.2f} to {distance[these].max():.2f} mm"
    )
    print(
        f"   together: {common.max():.3f} of the ups and downs repeat every {DISTANCES[common.argmax()]:.2f} mm, by "
        f"chance {level(chance[1]):.3f} at most in 99 of 100 trials"
    )
    print("   every strip:", " ".join(f"{d:.2f}" for d in distance))


def pool(every):
    count = min(lines.shape[1] for lines in every)
    window, waves = waves_of(count)
    common = lambda some: np.concatenate([repeats(lines[:, :count] * window, waves) for lines in some]).mean(0)
    share, random = common(every), np.random.default_rng(0)
    chance = [common([shuffled(lines, random, True) for lines in every]).max() for _ in range(TRIALS)]
    print(
        f"   {sum(map(len, every))} strips together: {share.max():.3f} of the ups and downs repeat every "
        f"{DISTANCES[share.argmax()]:.2f} mm, by chance {np.quantile(chance, 0.99):.3f} at most in 99 of 100 trials, "
        f"{max(chance):.3f} in all"
    )


def across(found):
    """For every piece its left edge, the share that repeats, at which distance and slope; and the most by chance."""
    lines = np.concatenate(list(found.values()))
    window, waves = waves_of(lines.shape[1])
    waves, random = waves[::3], np.random.default_rng(0)
    share = repeats(lines * window, waves).reshape(len(found), len(SLOPES), -1)
    chance = [repeats(shuffled(lines, random, True) * window, waves).max() for _ in range(TRIALS)]
    best = [np.unravel_index(piece.argmax(), piece.shape) for piece in share]
    return [(left, s.max(), DISTANCES[::3][d], SLOPES[k]) for left, s, (k, d) in zip(found, share, best)], chance


def main():
    global MM  # a long strip has larger pixels than a winding
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder in which `sheetwalk read` has worked")
    parser.add_argument("windings", nargs="+", help="numbers, or 36-49 for the strip that `read --join` made of these")
    parser.add_argument("--from", type=float, default=0, dest="begin", help="mm from the upper edge (default: 0)")
    parser.add_argument("--to", type=float, default=np.inf, help="mm from the upper edge (default: the lower edge)")
    parser.add_argument("--least", type=float, default=40, help="mm of papyrus that a strip needs (default: 40)")
    parser.add_argument("--shift", type=float, default=0, help="mm by which all cuts are moved (default: 0)")
    parser.add_argument("--pool", action="store_true", help="judge all windings together too")
    parser.add_argument("--across", type=float, metavar="WIDE", help="judge pieces of this width, in mm, as one")
    args, every = parser.parse_args(), {}
    for title in args.windings:
        files = "-".join(f"w{int(number):03d}" for number in title.split("-"))
        name = lambda what: args.out / "read" / f"{files}_{what}.png"
        papyrus, MM = small(name("papyrus"))
        moved = round(args.shift / MM)
        papyrus = papyrus[:, moved:] > 0
        rows = slice(int(args.begin / MM), int(min(args.to / MM, len(papyrus))))
        for what in ("ink", "control"):
            if name(what).exists():
                print(f"winding {title}, {SHOWN[what]}")
                ink = 1 - small(name(what))[0][:, moved:] / 255
                if args.across:
                    found, chance = across(pieces(ink, papyrus, rows, args.across, args.least))
                    print(
                        f"   by chance, at the best of all places, {np.quantile(chance, 0.99):.3f} of the ups and downs "
                        f"repeat at most in 99 of 100 trials, {max(chance):.3f} in all"
                    )
                    for left, share, distance, slope in found:
                        print(
                            f"   {(left + args.shift) / 10:4.1f} to {(left + args.shift + args.across) / 10:4.1f} cm from "
                            f"the left edge: {share:.3f}, every {distance:.2f} mm, along lines that rise "
                            f"{100 * slope:3.0f} mm in 10 cm" + (" *" if share > max(chance) else "")
                        )
                    continue
                found = strips(ink, papyrus, rows, args.least)
                every.setdefault(what, []).append(np.stack(list(found.values())))
                judge(found, args.shift)
    for what, lines in every.items() if args.pool else ():
        print(f"all windings, {SHOWN[what]}")
        pool(lines)


if __name__ == "__main__":
    main()
