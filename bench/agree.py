"""Where two programs number the windings of the same scroll: how right are they where they say the same?

    python bench/turncount.py PHercParis4 OUT THEIRS
    python bench/certify.py rows PHercParis4 OUT --save ours.npz
    python bench/certify.py rows PHercParis4 THEIRS --save theirs.npz
    python bench/agree.py ours.npz theirs.npz

Both files hold the same pairs of places on the rows that people have counted, with what one program says about them
(certify.py explains the pairs, the certificate and the ranges). Of the pairs for which both have a number this prints
how often it is the same, and how often it is right where it is the same, where it differs, and where the certificate
confirms every step on top. By chance: the second place of every pair is moved, for both programs to the same place.
"""

import sys

import numpy as np
from certify import Shares


def main(*files):
    ours, theirs = (np.load(file) for file in files)
    if not np.array_equal(ours["human"], theirs["human"]) or not np.allclose(ours["first"], theirs["first"]):
        sys.exit("these two files do not hold the same pairs")
    people = ours["human"]
    shares = Shares(ours["group"])
    for said, moved in (("both have a number", ""), ("the same by chance", "moved_")):
        both = ours[f"{moved}on"] & theirs[f"{moved}on"]
        one, two = ours[f"{moved}apart"], theirs[f"{moved}apart"]
        same = both & (one == two)
        sure = [same & kept[f"{moved}certified"] for kept in (ours, theirs)]
        print(f"{said}: {both.sum()} of {len(people)} pairs")
        for name, part, whole in (
            ("the first is right", one == people, both),
            ("the second is right", two == people, both),
            ("they say the same", same, both),
            ("  right there", one == people, same),
            ("  the first right where they differ", one == people, both & ~same),
            ("  the second right where they differ", two == people, both & ~same),
            ("the same, and certified on the first", sure[0], both),
            ("  right there", one == people, sure[0]),
            ("the same, and certified on both", sure[0] & sure[1], both),
            ("  right there", one == people, sure[0] & sure[1]),
        ):
            print(f"  {name:38s} {shares.text(part, whole)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
