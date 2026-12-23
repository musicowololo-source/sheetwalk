"""The compiled part of sheetwalk that reads the volumes.

All positions are voxels of the surface-prediction volume, ordered z, y, x. The four
questions answered here, for straight rays that cross the papyrus sheets:

1. where are the sheets?      `_find_sheets`: seven parallel rays have to agree
2. how many turns of papyrus  `_accumulate_turns`: integral of the Lasagna density
   lie between two sheets?
3. is anything hidden         `_walk`: follow both sheets sideways, in eight directions;
   between two sheets?        the number of sheets between them can never change
4. which crossings of two     `match_sheets`: follow each sheet of one ray to the other
   rays lie on one sheet?
"""

from collections import namedtuple

import numba as nb
import numpy as np

BRICK = 64  # edge of the bit-packed bricks that hold the surface mask
BRICK_BYTES = BRICK**3 // 8
BITS = np.array([bin(v).count("1") for v in range(256)], np.int64)  # set bits per byte
MAX_SHEETS = 64  # sheets kept on one ray
MAX_RUNS = 96  # raw mask runs kept on one ray
TURN_STEP = 2.0  # sampling step of the density integral, in voxels

# What the window of a scroll looks like in memory: chunks, and an index that tells in which
# row of the chunk arrays a place of the volume lies (-1: empty). The index is a ring along z,
# layer k is stored at k % (number of layers). `lo` and `hi` are the z range that may be read.
Mask = namedtuple("Mask", "bricks index lo hi")
Fields = namedtuple("Fields", "density nx ny index lo hi scale")

# See `generate.Settings` for the meaning of each number.
Probe = namedtuple("Probe", "rays radius reach min_votes tolerance directions steps stride snap patience")

# Columns of the sideways-walk votes: sheets seen between two neighbours after each step.
ONE, TWO, MORE, MERGED, LOST = range(5)


@nb.njit(inline="always")
def is_surface(mask, z, y, x):
    if z < mask.lo or z >= mask.hi or y < 0 or x < 0:
        return 0
    j, k = y >> 6, x >> 6
    if j >= mask.index.shape[1] or k >= mask.index.shape[2]:
        return 0
    b = mask.index[(z >> 6) % mask.index.shape[0], j, k]
    if b < 0:
        return 0
    byte = ((z & 63) << 9) | ((y & 63) << 3) | ((x & 63) >> 3)
    return (mask.bricks[b, byte] >> (x & 7)) & 1


@nb.njit(inline="always")
def _surface_at(mask, z, y, x):
    return is_surface(mask, int(np.floor(z + 0.5)), int(np.floor(y + 0.5)), int(np.floor(x + 0.5)))


@nb.njit(inline="always")
def _field_row(f, i, j, k):
    """Row of the chunk arrays that holds sample i, j, k."""
    c = f.nx.shape[1]
    if j < 0 or k < 0 or j // c >= f.index.shape[1] or k // c >= f.index.shape[2]:
        return -1
    return f.index[(i // c) % f.index.shape[0], j // c, k // c]


@nb.njit(inline="always")
def sheet_normal(f, z, y, x):
    """Unit normal of the papyrus from the nearest Lasagna sample; zeros where there is none."""
    if z < f.lo or z >= f.hi:
        return 0.0, 0.0, 0.0
    i = int(np.floor((z + 0.5) / f.scale))
    j = int(np.floor((y + 0.5) / f.scale))
    k = int(np.floor((x + 0.5) / f.scale))
    row, c = _field_row(f, i, j, k), f.nx.shape[1]
    if row < 0:
        return 0.0, 0.0, 0.0
    a, b = f.nx[row, i % c, j % c, k % c], f.ny[row, i % c, j % c, k % c]
    if a == 0 and b == 0:
        return 0.0, 0.0, 0.0
    nx, ny = (a - 128) / 127.0, (b - 128) / 127.0
    return np.sqrt(max(0.0, 1.0 - nx * nx - ny * ny)), ny, nx


@nb.njit(inline="always")
def _density(f, z, y, x):
    """Turns of papyrus per 1000 voxels, trilinear."""
    if z < f.lo + f.scale or z >= f.hi - f.scale:
        return 0.0
    z = (z + 0.5) / f.scale - 0.5
    y = (y + 0.5) / f.scale - 0.5
    x = (x + 0.5) / f.scale - 0.5
    i, j, k = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
    a, b, c = z - i, y - j, x - k
    n = f.density.shape[1]
    p, q, r = i % n, j % n, k % n
    total = 0.0
    if p < n - 1 and q < n - 1 and r < n - 1:  # all eight samples in one chunk
        row = _field_row(f, i, j, k)
        if row < 0:
            return 0.0
        d = f.density[row]
        total += (1 - a) * (1 - b) * (d[p, q, r] * (1 - c) + d[p, q, r + 1] * c)
        total += (1 - a) * b * (d[p, q + 1, r] * (1 - c) + d[p, q + 1, r + 1] * c)
        total += a * (1 - b) * (d[p + 1, q, r] * (1 - c) + d[p + 1, q, r + 1] * c)
        total += a * b * (d[p + 1, q + 1, r] * (1 - c) + d[p + 1, q + 1, r + 1] * c)
        return total
    for u in range(2):
        for v in range(2):
            for w in range(2):
                row = _field_row(f, i + u, j + v, k + w)
                if row >= 0:
                    share = (a if u else 1 - a) * (b if v else 1 - b) * (c if w else 1 - c)
                    total += share * f.density[row, (i + u) % n, (j + v) % n, (k + w) % n]
    return total


@nb.njit(nogil=True, cache=True)
def pack_bricks(chunk):
    """Split a binary chunk in 64-voxel bricks, one bit per voxel. Returns bricks and a used flag."""
    nz, ny, nx = chunk.shape[0] >> 6, chunk.shape[1] >> 6, chunk.shape[2] >> 6
    out = np.zeros((nz * ny * nx, BRICK_BYTES), np.uint8)
    used = np.zeros(nz * ny * nx, np.bool_)
    for z in range(chunk.shape[0]):
        for y in range(chunk.shape[1]):
            row = ((z & 63) << 9) | ((y & 63) << 3)
            for x in range(chunk.shape[2]):
                if chunk[z, y, x]:
                    b = ((z >> 6) * ny + (y >> 6)) * nx + (x >> 6)
                    out[b, row | ((x & 63) >> 3)] |= 1 << (x & 7)
                    used[b] = True
    return out, used


@nb.njit(parallel=True, cache=True)
def pick_seeds(mask, z0, z1, salt):
    """One random surface voxel per brick; the choice depends on the brick and the salt only."""
    ny, nx = mask.index.shape[1], mask.index.shape[2]
    b0, b1 = z0 >> 6, (z1 + 63) >> 6
    out = np.full(((b1 - b0) * ny * nx, 3), -1, np.int64)
    for q in nb.prange(len(out)):
        i, j, k = q // (ny * nx) + b0, (q // nx) % ny, q % nx
        b = mask.index[i % mask.index.shape[0], j, k]
        if b < 0:
            continue
        total = 0
        for v in mask.bricks[b]:
            total += BITS[v]
        np.random.seed((((i * 4096 + j) * 4096 + k) ^ salt) & 0x7FFFFFFF)
        left = np.random.randint(total)
        for byte in range(BRICK_BYTES):
            v = mask.bricks[b, byte]
            for bit in range(8):
                if (v >> bit) & 1:
                    if left == 0:
                        z = i * 64 + (byte >> 9)
                        if z0 <= z < z1:
                            out[q, 0] = z
                            out[q, 1] = j * 64 + ((byte >> 3) & 63)
                            out[q, 2] = k * 64 + ((byte & 7) << 3) + bit
                    left -= 1
            if left < 0:
                break
    return out


@nb.njit
def _frame(d):
    """Two unit vectors that span the plane across the ray."""
    axis = 0
    if abs(d[1]) < abs(d[axis]):
        axis = 1
    if abs(d[2]) < abs(d[axis]):
        axis = 2
    u = np.zeros(3)
    u[axis] = 1.0
    e = np.cross(d, u)
    e /= np.sqrt((e**2).sum())
    return e, np.cross(d, e)


@nb.njit
def _bundle(d, probe):
    """Offsets of the parallel rays: the middle one, then a ring."""
    e, f = _frame(d)
    out = np.zeros((probe.rays, 3))
    for j in range(1, probe.rays):
        a = 2 * np.pi * (j - 1) / (probe.rays - 1)
        out[j] = probe.radius * (np.cos(a) * e + np.sin(a) * f)
    return out


@nb.njit
def _find_sheets(mask, fields, o, d, bundle, back, probe, found):
    """Positions along the middle ray of the sheets that enough rays of the bundle meet."""
    step = 0.5
    samples = int((back + probe.reach) / step)
    cap = probe.rays * MAX_RUNS
    t, who = np.empty(cap), np.empty(cap, np.int64)
    m = 0
    for j in range(probe.rays):
        o0, o1, o2 = o[0] + bundle[j, 0], o[1] + bundle[j, 1], o[2] + bundle[j, 2]
        before, start, runs = 0, 0, 0
        for q in range(samples):
            s = -back + q * step
            now = _surface_at(mask, o0 + s * d[0], o1 + s * d[1], o2 + s * d[2])
            if now and not before:
                start = q
            if before and not now and runs < MAX_RUNS:
                s = -back + (start + q - 1) * 0.5 * step
                # slide along the sheet to the middle ray
                n0, n1, n2 = sheet_normal(fields, o0 + s * d[0], o1 + s * d[1], o2 + s * d[2])
                a = n0 * d[0] + n1 * d[1] + n2 * d[2]
                if abs(a) >= 0.5:
                    s += (bundle[j, 0] * n0 + bundle[j, 1] * n1 + bundle[j, 2] * n2) / a
                t[m], who[m] = s, j
                m += 1
                runs += 1
            before = now
    if m == 0:
        return 0
    order = np.argsort(t[:m])
    t, who = t[order], who[order]
    used = np.zeros(m, np.bool_)
    count = 0
    # greedy: keep taking the narrow window that holds the most different rays
    while count < MAX_SHEETS:
        best, first, last, spread = 0, -1, -1, 1e9
        for i in range(m):
            if used[i]:
                continue
            rays, votes, end = 0, 0, i
            for j in range(i, m):
                if used[j]:
                    continue
                if t[j] - t[i] > 2 * probe.tolerance:
                    break
                if not (rays >> who[j]) & 1:
                    rays |= 1 << who[j]
                    votes += 1
                    end = j
            if votes > best or (votes == best and t[end] - t[i] < spread):
                best, first, last, spread = votes, i, end, t[end] - t[i]
        if best < probe.min_votes:
            break
        total, n = 0.0, 0
        for j in range(first, last + 1):
            if not used[j]:
                total += t[j]
                n += 1
                used[j] = True
        found[count] = total / n
        count += 1
    found[:count] = np.sort(found[:count])
    return count


@nb.njit
def _accumulate_turns(fields, o, d, bundle, back, probe, sheets, n, turns):
    """Density integral along the bundle, read at each sheet."""
    q, total = 0, 0.0
    for i in range(n):
        while True:
            t0 = -back + q * TURN_STEP
            if t0 + TURN_STEP > sheets[i]:
                break
            total += _slice_turns(fields, o, d, bundle, probe, t0)
            q += 1
        part = (sheets[i] - t0) / TURN_STEP
        turns[i] = total + part * _slice_turns(fields, o, d, bundle, probe, t0)


@nb.njit
def _slice_turns(fields, o, d, bundle, probe, t0):
    t = t0 + 0.5 * TURN_STEP
    total, m = 0.0, 0
    for j in range(probe.rays):
        z = o[0] + bundle[j, 0] + t * d[0]
        y = o[1] + bundle[j, 1] + t * d[1]
        x = o[2] + bundle[j, 2] + t * d[2]
        n0, n1, n2 = sheet_normal(fields, z, y, x)
        w = abs(n0 * d[0] + n1 * d[1] + n2 * d[2])
        if w > 0:
            total += _density(fields, z, y, x) * w
            m += 1
    return total / m * TURN_STEP / 1000.0 if m else 0.0


@nb.njit
def _walk(mask, fields, o, d, sheets, n, probe, votes):
    """Follow all sheets of the ray sideways and count, step by step, what lies between them."""
    if n < 2:
        return
    e, f = _frame(d)
    at, missed, runs = np.empty(n), np.empty(n, np.int64), np.empty(MAX_RUNS)
    h = probe.stride
    for k in range(probe.directions):
        a = 2 * np.pi * k / probe.directions
        g = np.cos(a) * e + np.sin(a) * f
        at[:] = sheets[:n]
        missed[:] = 0
        for step in range(1, probe.steps + 1):
            r = (step - 1) * h
            o0, o1, o2 = o[0] + r * g[0], o[1] + r * g[1], o[2] + r * g[2]
            alive, lo, hi = 0, 1e9, -1e9
            for i in range(n):
                if missed[i] > probe.patience:
                    continue
                s = at[i]
                n0, n1, n2 = sheet_normal(fields, o0 + s * d[0], o1 + s * d[1], o2 + s * d[2])
                c = n0 * d[0] + n1 * d[1] + n2 * d[2]
                if abs(c) < 0.5:  # the sheet turns away from the ray
                    missed[i] = probe.patience + 1
                    continue
                at[i] = s - h * (g[0] * n0 + g[1] * n1 + g[2] * n2) / c
                alive += 1
                lo, hi = min(lo, at[i]), max(hi, at[i])
            if alive < 2:
                break
            o0, o1, o2 = o0 + h * g[0], o1 + h * g[1], o2 + h * g[2]
            # the mask runs met by the shifted ray
            q0, q1 = int(np.floor(lo)) - 6, int(np.ceil(hi)) + 7
            before, start, m = 0, 0, 0
            for q in range(q0, q1 + 1):
                now = 0
                if q < q1:
                    now = _surface_at(mask, o0 + q * d[0], o1 + q * d[1], o2 + q * d[2])
                if now and not before:
                    start = q
                if before and not now and m < MAX_RUNS:
                    runs[m] = 0.5 * (start + q - 1)
                    m += 1
                before = now
            for i in range(n):
                if missed[i] > probe.patience:
                    continue
                gap = 1e9
                for u in range(m):
                    if abs(runs[u] - at[i]) < abs(gap):
                        gap = runs[u] - at[i]
                if abs(gap) <= probe.snap:
                    at[i] += gap
                    missed[i] = 0
                else:
                    missed[i] += 1
            for i in range(n - 1):
                if missed[i] or missed[i + 1]:
                    votes[i, LOST] += 1
                elif at[i + 1] - at[i] < 2.5:
                    votes[i, MERGED] += 1
                else:
                    between = 0
                    for u in range(m):
                        if at[i] + 1.5 < runs[u] < at[i + 1] - 1.5:
                            between += 1
                    votes[i, min(between, MORE)] += 1


@nb.njit(parallel=True, cache=True)
def trace(mask, fields, seeds, normals, back, probe):
    """For each seed: sheet positions along its normal, density integral there, and walk votes.

    back: how far each ray goes against the direction of its normal.
    """
    n = len(seeds)
    sheets = np.full((n, MAX_SHEETS), np.nan, np.float32)
    turns = np.zeros((n, MAX_SHEETS), np.float32)
    votes = np.zeros((n, MAX_SHEETS, 5), np.int16)
    count = np.zeros(n, np.int16)
    for b in nb.prange(n):
        o, d = seeds[b].astype(np.float64), normals[b].astype(np.float64)
        bundle, found, total = _bundle(d, probe), np.empty(MAX_SHEETS), np.zeros(MAX_SHEETS)
        m = _find_sheets(mask, fields, o, d, bundle, back[b], probe, found)
        _accumulate_turns(fields, o, d, bundle, back[b], probe, found, m, total)
        _walk(mask, fields, o, d, found, m, probe, votes[b])
        sheets[b, :m] = found[:m]
        turns[b, :m] = total[:m]
        count[b] = m
    return sheets, turns, votes, count


@nb.njit(parallel=True, cache=True)
def normals_at(fields, points):
    out = np.zeros((len(points), 3))
    for i in nb.prange(len(points)):
        out[i, 0], out[i, 1], out[i, 2] = sheet_normal(fields, points[i, 0], points[i, 1], points[i, 2])
    return out


@nb.njit(inline="always")
def _nearest_run(mask, z, y, x, n0, n1, n2, reach):
    """Offset along n of the nearest centre of a run of mask voxels, 1e9 if none is in reach."""
    before, start, best = 0, 0, 1e9
    m = int(2 * reach) + 8
    for q in range(-m, m + 1):
        s = q * 0.5
        now = _surface_at(mask, z + s * n0, y + s * n1, x + s * n2)
        if now and not before:
            start = q
        if before and not now:
            centre = 0.25 * (start + q - 1)
            if abs(centre) < abs(best):
                best = centre
        before = now
    return best if abs(best) <= reach else 1e9


@nb.njit
def _follow(mask, fields, p0, p1, p2, o, d, stride, snap, patience, most):
    """Walk on a sheet from point p to the line o + t d. Returns t, or nan if the sheet is lost."""
    missed = 0
    for _ in range(most):
        n0, n1, n2 = sheet_normal(fields, p0, p1, p2)
        across = d[0] * n0 + d[1] * n1 + d[2] * n2
        if abs(across) < 0.5:
            return np.nan
        # where the line meets the tangent plane
        t = ((p0 - o[0]) * n0 + (p1 - o[1]) * n1 + (p2 - o[2]) * n2) / across
        v0, v1, v2 = o[0] + t * d[0] - p0, o[1] + t * d[1] - p1, o[2] + t * d[2] - p2
        left = np.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        share = 1.0 if left <= stride else stride / left
        p0, p1, p2 = p0 + share * v0, p1 + share * v1, p2 + share * v2
        s = _nearest_run(mask, p0, p1, p2, n0, n1, n2, snap)
        if s < 1e8:
            p0, p1, p2, missed = p0 + s * n0, p1 + s * n1, p2 + s * n2, 0
        else:
            missed += 1
            if missed > patience:
                return np.nan
        if left <= stride:
            return t + s / across if missed == 0 else np.nan
    return np.nan


@nb.njit(parallel=True, cache=True)
def match_sheets(mask, fields, origin, step, t, offsets, a, b, start, stride, snap, patience, most, tolerance):
    """For ray pairs a[q], b[q] and each crossing of a: the crossing of b on the same sheet, or -1.

    The answers for pair q begin at start[q] and follow the crossings of ray a[q].
    """
    out = np.full(start[-1], -1, np.int64)
    for q in nb.prange(len(a)):
        o, d = origin[a[q]], step[a[q]]
        first, last = offsets[b[q]], offsets[b[q] + 1]
        for i in range(offsets[a[q]], offsets[a[q] + 1]):
            s = _follow(
                mask,
                fields,
                o[0] + t[i] * d[0],
                o[1] + t[i] * d[1],
                o[2] + t[i] * d[2],
                origin[b[q]],
                step[b[q]],
                stride,
                snap,
                patience,
                most,
            )
            if np.isnan(s):
                continue
            near = first + np.argmin(np.abs(t[first:last] - s))
            if abs(t[near] - s) <= tolerance:
                out[start[q] + i - offsets[a[q]]] = near
    return out
