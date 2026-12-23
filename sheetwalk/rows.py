"""Rows of numbered points across the scroll, like those that annotators click sheet by sheet, and
strips of points along the sheets.

villa's spiral fit reads them as `relative_windings.json`: lines from the inside of the scroll to
its outside with a number on every sheet they cross, of which only the differences within a row
count. People have made 300 of them for PHerc. Paris 4. Here one row is laid in many directions at
regular heights, and every sheet that was counted beside the line gets a point.

The rays of the store say the same over short distances. A row ties all windings from the axis to
the outermost one together at once, which is what a fit that starts from nothing needs most.

A row holds together: every recount of `numbering` finds the same differences between its sheets.
Where one of them does not, the sheets on both sides are written as rows of their own.

A strip runs along the papyrus for up to two turns. Its points have no number, and that says that
one sheet goes through all of them (`same_windings.json`). It ends where a recount disagrees, too.
"""

import json

import numpy as np
from scipy.spatial import cKDTree

from . import numbering, store

EVERY, AROUND = 96, 48  # voxels in z from one height to the next, and rows in one turn
ABOVE, ASIDE = 10.0, 24.0  # voxels from the line within which a crossing can be a point of the row
REACH, THICK = 45.0, 4.0  # crossings so near, and so little off across the sheet, are on one sheet
SHORTEST = 8  # points in a row
STEP, BEND = 192.0, 0.1  # voxels or turns from one point of a strip to the next
WIDEST, LONGEST = 2.5, 2.0  # times as much ends a strip, and so do so many turns
MARGIN = 200  # voxels in z that a ray can reach beyond its origin


def crossings(root, axis, z, above):
    """Position, direction across the sheet, winding, recounts and turn of the numbered crossings around a height."""
    rays = store.read(root, (z - MARGIN, z + MARGIN))
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    points = rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray]
    known = (rays["winding"] > numbering.NONE) & (np.abs(points[:, 0] - z) < above)
    points, across, winding = points[known], rays["step"][ray[known]], rays["winding"][known].astype(int)
    moved = rays["recounts"][known].astype(int) if "recounts" in rays else np.zeros((len(points), 0), int)
    turn = numbering.angles(points, axis, rays["manifest"]["numbering"]["spiral_outward_sense"]) / (2 * np.pi)
    return points, across / np.linalg.norm(across, axis=1, keepdims=True), winding, moved, turn


def agreed(chosen, points, across, winding, moved, turn):
    """Number and recounts of the chosen crossings by the majority of all crossings on the same sheet."""
    near = cKDTree(points).query_ball_point(points[chosen], REACH, workers=-1)
    i = np.repeat(np.arange(len(chosen)), [len(n) for n in near])
    j = np.concatenate(near).astype(int) if len(i) else i
    same = np.abs(((points[j] - points[chosen[i]]) * across[j]).sum(1)) < THICK
    i, j = i[same], j[same]
    # beyond the half plane where windings begin the same sheet has the next number
    number = winding[j] + np.round(turn[j] - turn[chosen[i]]).astype(int)
    most = numbering.usual(i, number)[:, 0]
    right = number == most[i]
    return most, numbering.usual(i[right], moved[j[right]])


def rising(number):
    """Indices of the longest part of a sequence in which every number is larger than the last."""
    length, before = np.ones(len(number), int), np.full(len(number), -1)
    for i in range(1, len(number)):
        lower = np.flatnonzero(number[:i] < number[i])
        if len(lower):
            before[i] = lower[np.argmax(length[lower])]
            length[i] = length[before[i]] + 1
    chain = [int(length.argmax())] if len(number) else []
    while chain and before[chain[-1]] >= 0:
        chain.append(int(before[chain[-1]]))
    return np.array(chain[::-1], int)


def rows(root, axis, z_range, every=EVERY, around=AROUND):
    """Name, points z y x and winding numbers of all rows, the inner end first."""
    heights = np.arange(z_range[0] + every / 2, z_range[1], every)
    for level, z in enumerate(heights):
        points, across, winding, moved, turn = crossings(root, axis, z, ABOVE + REACH)
        if not len(points):
            continue
        out = points[:, 1:] - axis(points[:, 0])
        radius = np.linalg.norm(out, axis=1)
        # rows of neighbouring heights are laid in the gaps of each other
        line = np.round(turn * around - level % 2 / 2)
        off = turn - (line + level % 2 / 2) / around
        aside = radius * np.sin(2 * np.pi * np.abs(off))
        chosen = np.flatnonzero((np.abs(points[:, 0] - z) < ABOVE) & (aside < ASIDE))
        if not len(chosen):
            continue
        # carried to the direction of the line, if the cut lies between
        number, moved = agreed(chosen, points, across, winding, moved, turn)
        line, aside, radius = line[chosen].astype(int) % around, aside[chosen], radius[chosen]
        number += np.round(turn[chosen] - (line + level % 2 / 2) / around).astype(int)
        for direction in np.unique(line):
            k = np.flatnonzero(line == direction)
            k = k[np.lexsort((aside[k], number[k]))]
            k = k[np.append(True, np.diff(number[k]) > 0)]  # of every winding the crossing nearest to the line
            k = k[np.argsort(radius[k])]
            k = k[rising(number[k])]
            # sheets between which not every recount found the same difference go into rows of their own
            part = np.unique(moved[k], axis=0, return_inverse=True)[1].reshape(-1)
            for n in np.flatnonzero(np.bincount(part) >= SHORTEST):
                name = f"z{z:05.0f}_{(direction + level % 2 / 2) / around * 360:03.0f}" + (f"_{n}" if n else "")
                yield name, points[chosen[k[part == n]]], number[k[part == n]]


def strips(root, axis, z_range, every=EVERY):
    """Name and points z y x of pieces of sheet at the heights of the rows, in the order in which they run outward."""
    for z in np.arange(z_range[0] + every / 2, z_range[1], every):
        points, across, winding, moved, turn = crossings(root, axis, z, ABOVE + REACH)
        chosen = np.flatnonzero(np.abs(points[:, 0] - z) < ABOVE)
        if not len(chosen):
            continue
        number, moved = agreed(chosen, points, across, winding, moved, turn)
        along = number + turn[chosen]
        order = np.argsort(along)
        points, along, moved = points[chosen[order]], along[order], moved[order]
        strip, found = [0], []
        for i in range(1, len(along)):
            far, on = np.linalg.norm(points[i] - points[strip[-1]]), along[i] - along[strip[-1]]
            if far < STEP and on < BEND:
                continue
            broken = far > WIDEST * STEP or on > WIDEST * BEND or (moved[i] != moved[strip[-1]]).any()
            if broken or along[i] - along[strip[0]] > LONGEST:
                found.append(strip)
                strip = []
            strip.append(i)
        for k in (*found, strip):
            if len(k) >= SHORTEST:
                yield f"z{z:05.0f}_w{along[k[0]]:06.2f}", points[k], None


def write(collected, path, absolute=False):
    """A point collection file as VC3D writes them. Returns how many rows or strips and points it has.

    collected: name, points and their numbers, None for a strip
    absolute: the numbers count from the axis, not only the differences within a row
    """
    collections, count = {}, 0
    for name, points, number in collected:
        clicked = {
            str(count + i + 1): dict(creation_time=0, p=[round(float(v), 1) for v in p[::-1]])
            for i, p in enumerate(points)
        }
        for point, n in zip(clicked.values(), () if number is None else number):
            point["wind_a"] = float(n)
        count += len(clicked)
        collections[str(len(collections) + 1)] = dict(
            name=name, color=[0.2, 0.7, 0.3], metadata=dict(winding_is_absolute=absolute), points=clicked
        )
    with open(path, "w") as file:
        json.dump(dict(vc_pointcollections_json_version="1", collections=collections), file, separators=(",", ":"))
    return len(collections), count
