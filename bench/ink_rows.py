"""Does the ink on a winding stand in lines, as a text does? A test that needs no letter.

    sheetwalk read SCROLL OUT --windings N N --ink --control
    python bench/ink_rows.py OUT N [N ...] [--from MM] [--to MM]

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
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from sheetwalk.reading import PIXEL

BY = 4  # pixels of the picture that become one
MM = BY * PIXEL / 1000
WIDE = 3.745  # mm
FINE, COARSE, MOST = 0.35, 4.0, 2.5  # mm: what is kept is between these; and where it is cut off, in its spread
DISTANCES = np.arange(4.0, 7.005, 0.01)
ALIKE = 0.15  # mm
BLOCKS = 3.0, 5.0  # mm
TRIALS = 1000
SHOWN = dict(ink="ink", control="layers in reverse order")

Image.MAX_IMAGE_PIXELS = None


def small(file):
    picture = np.asarray(Image.open(file).convert("L"), np.float32)
    height, width = (n // BY for n in picture.shape)
    return picture[: height * BY, : width * BY].reshape(height, BY, width, BY).mean((1, 3))


def strips(ink, papyrus, rows, least=40.0):
    """For every strip that can be judged its number, and how much ink each of its rows has: spread 1, 0 where nothing counts."""
    wide, found = round(WIDE / MM), {}
    for k in range(ink.shape[1] // wide):
        there = papyrus[rows, k * wide : (k + 1) * wide]
        count = there.sum(1)
        good = count >= wide / 2
        if good.sum() * MM < least:
            continue
        line = np.where(there, ink[rows, k * wide : (k + 1) * wide], 0).sum(1) / np.maximum(count, 1) * good
        smooth = [
            gaussian_filter1d(line, s / MM) / np.maximum(gaussian_filter1d(good * 1.0, s / MM), 1e-3)
            for s in (FINE, COARSE)
        ]
        line = np.where(good, smooth[0] - smooth[1], 0)
        found[k] = np.clip(line / (line[good].std() + 1e-9), -MOST, MOST)
    return found


def repeats(lines, waves):
    """For every strip and distance the share of its rows' ups and downs that repeats at this distance."""
    lines = lines[:, ::BY]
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
    window = np.hanning(lines.shape[1])
    waves = np.exp(-2j * np.pi * np.arange(lines.shape[1])[::BY] * MM / DISTANCES[:, None])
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
    window = np.hanning(count)
    waves = np.exp(-2j * np.pi * np.arange(count)[::BY] * MM / DISTANCES[:, None])
    common = lambda some: np.concatenate([repeats(lines[:, :count] * window, waves) for lines in some]).mean(0)
    share, random = common(every), np.random.default_rng(0)
    chance = [common([shuffled(lines, random, True) for lines in every]).max() for _ in range(TRIALS)]
    print(
        f"   {sum(map(len, every))} strips together: {share.max():.3f} of the ups and downs repeat every "
        f"{DISTANCES[share.argmax()]:.2f} mm, by chance {np.quantile(chance, 0.99):.3f} at most in 99 of 100 trials, "
        f"{max(chance):.3f} in all"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder in which `sheetwalk read` has worked")
    parser.add_argument("windings", type=int, nargs="+")
    parser.add_argument("--from", type=float, default=0, dest="begin", help="mm from the upper edge (default: 0)")
    parser.add_argument("--to", type=float, default=np.inf, help="mm from the upper edge (default: the lower edge)")
    parser.add_argument("--least", type=float, default=40, help="mm of papyrus that a strip needs (default: 40)")
    parser.add_argument("--shift", type=float, default=0, help="mm by which all cuts are moved (default: 0)")
    parser.add_argument("--pool", action="store_true", help="judge all windings together too")
    args, every = parser.parse_args(), {}
    for number in args.windings:
        name = lambda what: args.out / "read" / f"w{number:03d}_{what}.png"
        moved = round(args.shift / MM)
        papyrus = small(name("papyrus"))[:, moved:] > 0
        rows = slice(int(args.begin / MM), int(min(args.to / MM, len(papyrus))))
        for what in ("ink", "control"):
            if name(what).exists():
                print(f"winding {number}, {SHOWN[what]}")
                found = strips(1 - small(name(what))[:, moved:] / 255, papyrus, rows, args.least)
                every.setdefault(what, []).append(np.stack(list(found.values())))
                judge(found, args.shift)
    for what, lines in every.items() if args.pool else ():
        print(f"all windings, {SHOWN[what]}")
        pool(lines)


if __name__ == "__main__":
    main()
