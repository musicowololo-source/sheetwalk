"""Lay a whole winding flat as rigidly as possible.

A winding is traced slice by slice, and its rows are these slices. Where the sheet leans over or is folded, a slice
cuts it at a slant, and rows laid side by side show it sheared, squeezed and torn. But papyrus hardly stretches, so
there is one better layout: the one in which every small triangle keeps its shape. It is found by turns (L. Liu and
others, *A Local/Global Approach to Mesh Parameterization*, 2008): every triangle is rotated the way it lies now,
then all points move together to where these triangles fit best. The way they have moved in the last turns tells where
they are going, which saves more than half of the turns.

Papyrus is torn, and nothing tells how a loose piece lies to the rest but the scroll itself: it goes to where its
nearest neighbours there are.
"""

import numba as nb
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

NODES = 6  # points of a row between the unknowns, in between the layout is linear. Rows may be torn: each has its own
LONGEST = 4.0  # steps of the grid; a longer edge leads to another sheet
BLOCK = 2**20  # triangles that are added up at once, for the sake of memory
SEWN, ASIDE, SLANT = (
    2.5,
    150,
    0.35,
)  # sewing torn rows: longest edge, columns out of step, rise of an edge off the sheet
FLATTEST = 0.05  # least weight of an edge, or flat triangles would push
ROUNDS, STILL = 22, 0.02  # turns taken at most, and the movement in steps at which they end
DOUBT, LOOSE = (7, 14), 0.25  # turns in which triangles are trusted anew, and the misfit that halves the trust in one
LAST = 6  # turns that tell where the points are going
HOLD = 1e-3  # weight of the first layout. It places what hangs together nowhere
RIM = 0.5  # steps by which the sheet is drawn out beyond its rim, which does not run along the grid
BAD = 0.5  # misfit from which on a triangle gives way to any other that lies on the same place
SQUEEZED = 1.5  # steps in the scroll on one step of the flat sheet: a triangle with more is not drawn out
TORN = 2.0  # steps in the scroll between neighbours on the new grid from which on they are not on one sheet
CRUMB = 400  # points of a loose piece at least, to be kept: a letter takes about as many
PAIRS, MANY = 200, 4000  # nearest neighbours that tell where a loose piece belongs, and its points that look for them
AROUND = 200.0  # steps that a turn around the axis counts when neighbours are looked for: the next winding is near
BESIDE = 20.0  # steps to its neighbours up to which they tell the place of a loose piece, or else its turn does
SECTORS = 64  # of a turn, in which it is known how far along the largest piece it lies
STEEP = 1.5  # voxels on the flat sheet for one in the scroll, at the most, on the way to a place beside a piece
ASKEW = 0.25  # radians by which a loose piece may lean to the side more than the largest one does
ENDS, NEXT = 0.1, 6.0  # the way around: share of a winding at either end that is looked at, steps to the sheet on top
ENOUGH = 0.25  # share of the rows in which the two ends have to lie on each other


@nb.njit(nogil=True, cache=True)
def _shape(a, b, c, longest):
    """A triangle on its own plane: the length from a to b, and where c lies. All 0 if an edge is too long."""
    uu, uv, vv = 0.0, 0.0, 0.0
    for k in range(3):
        u, v = b[k] - a[k], c[k] - a[k]
        uu, uv, vv = uu + u * u, uv + u * v, vv + v * v
    far = uu - 2 * uv + vv
    if not (uu + vv < np.inf) or max(uu, vv, far) > longest**2 or min(uu, vv, far) < 1e-6:
        return 0.0, 0.0, 0.0
    long = np.sqrt(uu)
    return long, uv / long, np.sqrt(max(vv - uv * uv / uu, 1e-9))


@nb.njit(nogil=True, cache=True)
def _across(points, r, c, back):
    """Unit normal of the sheet at a point, from its own row and the one `back` rows further. NaN where there is none."""
    rows, columns = points.shape[:2]
    out = np.full(3, np.nan)
    if 0 <= r + back < rows and 0 < c < columns - 1:
        along, up = points[r, c + 1] - points[r, c - 1], (points[r + back, c] - points[r, c]) * back
        for k in range(3):
            out[k] = along[(k + 1) % 3] * up[(k + 2) % 3] - along[(k + 2) % 3] * up[(k + 1) % 3]
        out /= np.sqrt((out**2).sum())
    return out


@nb.njit(nogil=True, cache=True)
def _sewn(points, r, there, c, step):
    """The point of the row `there` with which the sheet goes on from two neighbours of the row r, -1 if it ends."""
    middle, best, at = (points[r, c] + points[r, c + 1]) / 2, (SEWN * step) ** 2, -1
    if not (middle[0] < np.inf):
        return -1
    for k in range(max(c - ASIDE, 0), min(c + ASIDE, points.shape[1])):
        square = ((points[there, k] - middle) ** 2).sum()
        if square < best:
            best, at = square, k
    if at < 0:
        return -1
    way, one, other = (
        points[there, at] - middle,
        _across(points, r, c, r - there),
        _across(points, there, at, there - r),
    )
    rise = max(abs((way * one).sum()), abs((way * other).sum()))
    return at if rise < SLANT * np.sqrt(best) + 2 and (one * other).sum() > 0.5 else -1


@nb.njit(nogil=True, cache=True)
def triangles(points, step):
    """Small triangles between the points of a grid: the three corners as flat indices, and the shape of each.

    Two in every square of neighbours. Where squares are torn, because one row is out of step with the next, the
    rows are sewn together: two neighbours in the one row, and the point of the other that is nearest to them.
    """
    rows, columns = points.shape[:2]
    corners, shapes = np.empty((4 * rows * columns, 3), np.int32), np.empty((4 * rows * columns, 3))
    count, whole = 0, np.zeros((rows, columns), np.bool_)
    for r in range(rows - 1):
        for c in range(columns - 1):
            one = _shape(points[r, c], points[r, c + 1], points[r + 1, c], LONGEST * step)
            two = _shape(points[r + 1, c + 1], points[r + 1, c], points[r, c + 1], LONGEST * step)
            if one[0] > 0 and two[0] > 0:
                whole[r, c], first = True, r * columns + c
                corners[count] = first, first + 1, first + columns
                corners[count + 1] = first + columns + 1, first + columns, first + 1
                shapes[count], shapes[count + 1] = one, two
                count += 2
    for r in range(rows - 1):
        for c in range(columns - 1):
            for here, there in ((r, r + 1), (r + 1, r)):
                k = -1 if whole[r, c] else _sewn(points, here, there, c, step)
                if k < 0:
                    continue
                i, j = (c, c + 1) if here < there else (c + 1, c)  # all triangles go round the same way
                shape = _shape(points[here, i], points[here, j], points[there, k], LONGEST * step)
                if shape[0] > 0:
                    corners[count] = here * columns + i, here * columns + j, there * columns + k
                    shapes[count] = shape
                    count += 1
    return corners[:count], shapes[:count]


@nb.njit(nogil=True, cache=True)
def _weights(shapes):
    """The weight of each edge of a triangle: the cotangent of the angle that lies opposite."""
    out = np.empty(shapes.shape)
    for t in range(len(shapes)):
        long, x, y = shapes[t]  # corners at 0, 0 and at long, 0 and at x, y
        out[t] = x / y, (long - x) / y, (x * (x - long) + y * y) / (long * y)
    return np.maximum(out, FLATTEST)


@nb.njit(nogil=True, cache=True)
def _turned(corners, shapes, weights, trust, place, pull):
    """Rotate every triangle the way it lies now, and add up in `pull` how it pulls at its corners.

    Returns how badly each one fits, by which share of their length its edges are off, and the strain on all of them.
    """
    pull[:] = 0
    misfit, now, strain = np.empty(len(corners)), np.empty((3, 2)), 0.0
    for t in range(len(corners)):
        long, x, y = shapes[t]
        # edges opposite to the corners 0, 1, 2: from 1 to 2, from 2 to 0, from 0 to 1
        ex, ey = (x - long, -x, long), (y, -y, 0.0)
        s, c = 0.0, 0.0
        for k in range(3):
            i, j, w = corners[t, (k + 1) % 3], corners[t, (k + 2) % 3], weights[t, k]
            now[k, 0], now[k, 1] = place[j, 0] - place[i, 0], place[j, 1] - place[i, 1]
            c += w * (now[k, 0] * ex[k] + now[k, 1] * ey[k])
            s += w * (now[k, 1] * ex[k] - now[k, 0] * ey[k])
        size, off, whole = max(np.hypot(c, s), 1e-12), 0.0, 0.0
        c, s = c / size, s / size
        for k in range(3):
            i, j, w = corners[t, (k + 1) % 3], corners[t, (k + 2) % 3], weights[t, k]
            gx, gy = c * ex[k] - s * ey[k], s * ex[k] + c * ey[k]
            whole += w * (gx * gx + gy * gy)
            gx, gy = gx - now[k, 0], gy - now[k, 1]
            off += w * (gx * gx + gy * gy)
            gx, gy = w * trust[t] * gx, w * trust[t] * gy
            pull[j, 0] += gx
            pull[j, 1] += gy
            pull[i, 0] -= gx
            pull[i, 1] -= gy
        misfit[t] = np.sqrt(off / whole)
        strain += trust[t] * off
    return misfit, strain


def _springs(i, j, weight, count):
    """The matrix of springs between pairs of points."""
    ends = np.concatenate([i, j]), np.concatenate([j, i])
    pairs = sparse.coo_matrix((np.tile(-weight, 2), ends), (count, count)).tocsr()
    return pairs - sparse.diags(np.asarray(pairs.sum(1)).ravel())


def _spread(rows, columns):
    """How many unknowns a row has, and the matrix from all of them to all points of the grid."""
    many = max((columns - 2) // NODES + 2, 2)
    before = np.minimum(np.arange(columns) // NODES, many - 2)
    first, share = (
        (np.arange(rows)[:, None] * many + before).ravel(),
        np.tile(np.arange(columns) / NODES - before, rows),
    )
    values, places = np.stack([1 - share, share], 1).ravel(), np.stack([first, first + 1], 1).ravel()
    ends = 2 * np.arange(rows * columns + 1)
    return many, sparse.csr_matrix((values, places, ends), (rows * columns, rows * many))


def _halved(grid):
    """The points of a grid in an order in which they are quickly solved for: both halves, then the line between."""
    if grid.size <= 64:
        return [grid.ravel()]
    grid = grid if len(grid) >= len(grid.T) else grid.T
    middle = len(grid) // 2
    return [*_halved(grid[:middle]), *_halved(grid[middle + 1 :]), grid[middle]]


def _solver(springs, order):
    """Solves for the places of points that hang on springs."""
    options = dict(SymmetricMode=True)
    solver = splu(springs.tocsr()[order].tocsc()[:, order], permc_spec="NATURAL", diag_pivot_thresh=0, options=options)
    back = np.argsort(order)
    return lambda pull: solver.solve(pull[order])[back]


def _leap(turns):
    """Where the last turns lead: the mix of them that would have moved the points least (D. G. Anderson, 1965).

    turns: for each of them how it moved the points, and where to
    """
    moves, ends = (np.stack([turn[k].ravel() for turn in turns], 1) for k in (0, 1))
    less, back = moves[:, -1:] - moves[:, :-1], ends[:, -1:] - ends[:, :-1]
    square = less.T @ less
    share = np.linalg.solve(square + 1e-10 * np.trace(square) * np.eye(len(square)), less.T @ moves[:, -1])
    return (ends[:, -1] - back @ share).reshape(-1, 2)


def layout(points, step):
    """Where the points of a grid lie on the flat sheet: for each the way along the rows and across them, in voxels.

    points: rows x columns x 3, NaN where there is nothing
    Returns also the corners of all triangles, and how badly each of them fits.
    """
    (rows, columns), count = points.shape[:2], points.shape[0] * points.shape[1]
    corners, shapes = triangles(points, float(step))
    weights, (many, spread) = _weights(shapes), _spread(rows, columns)
    gather, unknown = spread.T.tocsr(), np.arange(rows * many).reshape(rows, many)
    first = np.stack([unknown % many * NODES, unknown // many], -1).reshape(-1, 2) * float(step)
    pairs = [(unknown[:, :-1], unknown[:, 1:]), (unknown[:-1], unknown[1:])]
    i, j = (np.concatenate([pair[k].ravel() for pair in pairs]) for k in (0, 1))
    hold = _springs(i, j, np.full(len(i), HOLD), len(first)) + sparse.csr_matrix(
        ([HOLD], ([0], [0])), (len(first),) * 2
    )
    springs = hold
    for begin in range(0, len(corners), BLOCK):
        some, weight = corners[begin : begin + BLOCK], weights[begin : begin + BLOCK].T.ravel()
        ends = (np.concatenate([some[:, (k + n) % 3] for k in range(3)]) for n in (1, 2))
        springs = springs + gather @ _springs(*ends, weight, count) @ spread
    solve = _solver(springs, np.concatenate(_halved(unknown)))
    now, turns, before, trust, pull = first, [], np.inf, np.ones(len(corners)), np.empty((count, 2))
    for turn in range(ROUNDS):
        misfit, strain = _turned(corners, shapes, weights, trust, spread @ now, pull)
        if turn in DOUBT:
            trust = 1 / (1 + (misfit / LOOSE) ** 2)
            misfit, strain = _turned(corners, shapes, weights, trust, spread @ now, pull)
            turns, before = [], np.inf
        if strain > before:  # the last leap was too long
            now, before, turns = turns[-1][1], np.inf, []
            continue
        end, before = now + solve(gather @ pull + hold @ (first - now)), strain
        turns = [*turns, (end - now, end)][-LAST:]
        now = _leap(turns) if len(turns) > 1 else end
        if np.abs(turns[-1][0]).max() < STILL * step:
            break
    return spread @ now, corners, misfit


@nb.njit(nogil=True, cache=True)
def _top(first, ahead, i):
    """The first point of the piece that i belongs to, and how far i is ahead of it. Makes the way there shorter."""
    top, far = i, 0.0
    while first[top] != top:
        far += ahead[top]
        top = first[top]
    on = far
    while first[i] != top and i != top:
        first[i], ahead[i], i, on = top, on, first[i], on - ahead[i]
    return top, far


@nb.njit(nogil=True, cache=True)
def _hanging(corners, turn):
    """What hangs together by triangles: for every point the first one of its piece, and its turn counted on from there.

    turn: how far around the axis every point lies, from 0 to 1
    """
    first, ahead = np.arange(len(turn)), np.zeros(len(turn))
    for t in range(len(corners)):
        for k in (1, 2):
            i, j = corners[t, 0], corners[t, k]
            (top, far), (other, off) = _top(first, ahead, i), _top(first, ahead, j)
            if top != other:
                on = turn[j] - turn[i]
                first[other], ahead[other] = top, far + on - np.round(on) - off
    out = np.empty(len(turn))
    for i in range(len(turn)):
        top, far = _top(first, ahead, i)
        out[i] = turn[top] + far
    return first, out


def slope(points, axis):
    """The way from each point of a grid to the next, measured to one side only where the other one has none."""
    none = np.full_like(np.take(points, [0], axis), np.nan)
    before, after = (np.diff(points, axis=axis, **{side: none}) for side in ("prepend", "append"))
    return np.where(np.isnan(before), after, np.where(np.isnan(after), before, (before + after) / 2))


def _beyond(points, place, shape, at, to):
    """The way on the flat sheet that leads from the points `at` of a grid to places in the scroll beside them."""
    (row, column), on, sides = np.unravel_index(at, shape), np.array([[-1], [0], [1]]), []
    for r, c in ((row + on, column + 0 * on), (row + 0 * on, column + on)):
        index = np.ravel_multi_index((r, c), shape, mode="clip")
        inside = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1]) & np.isfinite(points[index, 0])
        three = np.where(inside[..., None], np.concatenate([points[index], place[index]], -1), np.nan)
        sides.append(slope(three, 0)[1])
    three, flat = np.split(np.stack(sides, 1), [3], -1)
    share = np.linalg.pinv(np.nan_to_num(three @ three.swapaxes(1, 2))) @ (three @ (to - points[at])[..., None])
    way, far = (share.swapaxes(1, 2) @ flat)[:, 0], np.linalg.norm(to - points[at], axis=1)
    # where the sheet is crumpled at that place its two directions can be nearly the same, and lead anywhere
    return way * np.minimum(1, STEEP * far / np.maximum(np.linalg.norm(way, axis=1), 1e-9))[:, None]


def _by_turn(place, height, on, longest):
    """Tells where on the flat sheet points belong by their height in the scroll and their turn, as on the piece given.

    longest: voxels that a turn around the axis can be long at the most. A small piece tells little about a whole turn,
             or about how a sheet leans, so what it says is taken only as far as it is possible
    """
    order = np.argsort(on)
    begin = np.unique(np.floor(on[order] * SECTORS), return_index=True)[1][1:]
    turn, along = (np.array([np.median(part) for part in np.split(a[order], begin)]) for a in (on, place[:, 0]))
    whole = np.clip(np.polyfit(on, place[:, 0], 1)[0], -longest, longest)
    turn = np.concatenate([[turn[0] - 1], turn, [turn[-1] + 1]])
    along = np.concatenate([[along[0] - whole], along, [along[-1] + whole]])
    known = np.column_stack([height, place[:, 0]])
    middle, level = known.mean(0), place[:, 1].mean()
    lean = np.linalg.lstsq(known - middle, place[:, 1] - level, rcond=None)[0].clip(-STEEP, STEEP)

    def belongs(height, on):
        x = np.interp(on, turn, along)
        return np.stack([x, level + (np.column_stack([height, x]) - middle) @ lean], 1)

    return belongs


def gathered(place, points, turn, corners, step):
    """The layout with every loose piece where it belongs, and which triangles are on a piece that is worth keeping.

    A piece that hangs together with nothing has its place from the first layout, which can be far off where a scroll
    is crushed. The largest one stays. The others follow by their size: each is set upright and moved to where those of
    its points say that lie nearest to a larger one, on the same turn around the axis. If they are far from any, the
    turn has to do.
    turn: how far around the axis every point lies, from 0 to 1
    """
    first, on = _hanging(corners, turn)
    used, points, shape = np.unique(corners), points.reshape(-1, 3), points.shape[:2]
    used = used[np.argsort(first[used], kind="stable")]
    parts = np.split(used, np.flatnonzero(np.diff(first[used])) + 1)
    parts = sorted(parts, key=len, reverse=True)
    parts = [part for part in parts if len(part) >= CRUMB] or parts[:1]
    place, keep, trees = place.copy(), np.zeros(len(place), bool), []
    for part in parts:
        keep[part] = True
        on[part] -= np.floor(np.median(on[part]))
    longest = 2 * np.ptp(points[used, 1:], 0).sum()  # around the box that holds the winding
    belongs = _by_turn(place[parts[0]], points[parts[0], 0], on[parts[0]], longest)
    rises = [_slope(corners[first[corners[:, 0]] == first[part[0]]], place, points[:, 0]) @ [1, 1j] for part in parts]
    for part, rise in zip(parts, rises):
        near = np.column_stack([points[part], on[part] * AROUND * step])
        if trees:
            lean = np.angle(rises[0] / rise) if rise else 0
            if abs(lean) > ASKEW:
                way, middle = np.exp(1j * lean), place[part].mean(0)
                place[part] = (place[part] - middle) @ [[way.real, way.imag], [-way.imag, way.real]] + middle
            some = np.arange(0, len(part), max(len(part) // MANY, 1))
            away, at = np.full(len(some), np.inf), np.zeros(len(some), np.int64)
            for tree, larger in trees:
                far, found = tree.query(near[some], distance_upper_bound=away.max())
                at = np.where(far < away, larger[np.minimum(found, len(larger) - 1)], at)
                away = np.minimum(far, away)
            best = np.argsort(away)[:PAIRS]
            here, at = part[some[best]], at[best]
            if np.median(np.linalg.norm(points[here] - points[at], axis=1)) < BESIDE * step:
                to = place[at] + _beyond(points, place, shape, at, points[here])
            else:
                here = part[some]
                to = belongs(points[here, 0], on[here])
            place[part] += np.nanmedian(to - place[here], 0)
        trees.append((cKDTree(near), part))
    return place, keep[corners[:, 0]]


@nb.njit(nogil=True, cache=True)
def _squeezed(corners, place, points):
    """How far one step on the flat sheet leads in the scroll, by every triangle: the mean of all directions."""
    out = np.empty(len(corners))
    for t in range(len(corners)):
        a, b, c = corners[t]
        bx, by = place[b, 0] - place[a, 0], place[b, 1] - place[a, 1]
        cx, cy = place[c, 0] - place[a, 0], place[c, 1] - place[a, 1]
        square = 0.0
        for k in range(3):
            u, v = points[b, k] - points[a, k], points[c, k] - points[a, k]
            square += (u * cy - v * by) ** 2 + (v * bx - u * cx) ** 2
        out[t] = np.sqrt(square / 2) / max(abs(bx * cy - by * cx), 1e-9)
    return out


@nb.njit(nogil=True, cache=True)
def _fill(corners, place, values, order, beyond, out):
    """Give every point of a regular grid the values there of the triangle that lies on it, the last one in order.

    beyond: steps of the grid by which every triangle reaches further than its edges
    """
    rows, columns = out.shape[:2]
    for t in order:
        a, b, c = corners[t]
        ax, ay, bx, by, cx, cy = place[a, 0], place[a, 1], place[b, 0], place[b, 1], place[c, 0], place[c, 1]
        whole = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(whole) < 1e-9:
            continue
        # as shares of the way from an edge to the corner opposite: off b, off c, off a
        off = -beyond / abs(whole) - 1e-6
        off_b, off_c, off_a = (
            off * np.hypot(cx - ax, cy - ay),
            off * np.hypot(bx - ax, by - ay),
            off * np.hypot(cx - bx, cy - by),
        )
        top, bottom = int(np.ceil(min(ay, by, cy) - beyond - 1e-6)), int(np.floor(max(ay, by, cy) + beyond + 1e-6))
        left, right = int(np.ceil(min(ax, bx, cx) - beyond - 1e-6)), int(np.floor(max(ax, bx, cx) + beyond + 1e-6))
        for i in range(max(top, 0), min(bottom, rows - 1) + 1):
            for j in range(max(left, 0), min(right, columns - 1) + 1):
                v = ((j - ax) * (cy - ay) - (i - ay) * (cx - ax)) / whole
                w = ((bx - ax) * (i - ay) - (by - ay) * (j - ax)) / whole
                if v > off_b and w > off_c and 1 - v - w > off_a:
                    for k in range(out.shape[2]):
                        out[i, j, k] = (1 - v - w) * values[a, k] + v * values[b, k] + w * values[c, k]


@nb.njit(nogil=True, cache=True)
def _slope(corners, place, height):
    """Which way a height rises on the flat sheet, in the mean of all triangles."""
    along, across = 0.0, 0.0
    for t in range(len(corners)):
        a, b, c = corners[t]
        one, two = height[b] - height[a], height[c] - height[a]
        along += one * (place[c, 1] - place[a, 1]) - two * (place[b, 1] - place[a, 1])
        across += two * (place[b, 0] - place[a, 0]) - one * (place[c, 0] - place[a, 0])
    return np.array([along, across])


def around(place, points, way, step):
    """The way once around the scroll on the flat sheet: from places at the beginning of a winding to those at its end
    that lie on top of them. None if too little is left of either.

    way: about the same way
    """
    row, along = place @ [-way[1], way[0]] // step, place @ way
    edge = ENDS * np.ptp(along)
    first, last = np.flatnonzero(along < along.min() + edge), np.flatnonzero(along > along.max() - edge)
    away, near = cKDTree(points[last]).query(points[first], distance_upper_bound=NEXT * step)
    first, last = first[np.isfinite(away)], last[near[np.isfinite(away)]]
    if not len(first):
        return None
    _, back = cKDTree(points[first]).query(points[last])  # one that lies beside the end is not the nearest of its own
    both = np.linalg.norm(points[first[back]] - points[first], axis=-1) < 2 * step
    enough = len(np.unique(row[first[both]])) > ENOUGH * len(np.unique(row))
    return np.median(place[last[both]] - place[first[both]], 0) if enough else None


def upright(corners, place, points, step):
    """How to turn the layout as a whole. The rows are to run the way around the scroll, for that is what the lines of
    its text do. Where it cannot be told, the axis of the scroll is to run straight across them on average."""
    rise, used = _slope(corners, place, points[:, 0]), np.unique(corners)
    way = np.array([rise[1], -rise[0]]) / max(np.linalg.norm(rise), 1e-9)
    found = around(place[used], points[used], way, step) if way.any() else None
    if found is not None:
        way = found / np.linalg.norm(found)
    return np.array([way, [-way[1], way[0]]]).T if way.any() else np.eye(2)


def parted(points, weight, step):
    """Which points of a surface are to stay. Where two parts of it lie side by side on the grid but far apart in the
    scroll, those with less weight go, or a sheet would seem to lead from the one to the other. So does what is not
    the corner of any square."""
    there = np.isfinite(points[..., 0])
    for axis in (0, 1):
        stay, value, place = (a.swapaxes(0, axis) for a in (there, weight, points))
        far, less = np.linalg.norm(np.diff(place, axis=0), axis=-1) > TORN * step, value[:-1] < value[1:]
        stay[:-1] &= ~(far & less)
        stay[1:] &= ~(far & ~less)
    square = np.pad(there[:-1, :-1] & there[1:, :-1] & there[:-1, 1:] & there[1:, 1:], 1)
    return square[1:, 1:] | square[:-1, 1:] | square[1:, :-1] | square[:-1, :-1]


def as_laid(points, step):
    """The layout of a surface that was laid flat before: every point where it lies on its grid. See `layout`."""
    corners, (row, column) = triangles(points, float(step))[0], np.indices(points.shape[:2])
    return np.stack([column, row], -1).reshape(-1, 2) * float(step), corners, np.zeros(len(corners))


def lay_flat(points, step, more=None, turn=None, laid=False):
    """A surface on a new regular grid with the same step, which keeps lengths and angles as well as they let it.

    points: rows x columns x 3, NaN where there is nothing
    more: other values at the points, rows x columns x n. Where a surface lies on itself, the part with the larger
          first one of them wins
    turn: how far around the axis of the scroll every point lies, from 0 to 1, to put loose pieces where they belong
    laid: the surface was laid flat before, only its loose pieces are to be moved
    Returns points and values on the new grid, NaN where there is nothing.
    """
    points = np.where(np.isfinite(points).all(-1, keepdims=True), points, np.nan).astype(float)
    more = np.zeros((*points.shape[:2], 1)) if more is None else np.asarray(more, float)
    place, corners, misfit = (as_laid if laid else layout)(points, step)
    if not len(corners):
        return points, more
    if turn is not None:
        place, keep = gathered(place, points, np.nan_to_num(turn).ravel(), corners, step)
        corners, misfit = corners[keep], misfit[keep]
    used = np.unique(corners)
    values = np.concatenate([points, more], -1).reshape(len(place), -1)
    flat = place @ upright(corners, place, values[:, :3], step) / step
    flat -= np.angle(np.exp(2j * np.pi * flat[used]).mean(0)) / (2 * np.pi)  # rows that need not move stay rows
    flat -= np.ceil(flat[used].min(0) - RIM)
    out = np.full((*(np.floor(flat[used].max(0) + RIM).astype(int)[::-1] + 1), values.shape[1]), np.nan)
    last = np.where(misfit > BAD, np.ptp(values[used, 3]) + 1, 0)
    order = np.argsort(values[corners, 3].min(1) - last, kind="stable")
    even = _squeezed(corners, flat, values) <= SQUEEZED * step
    _fill(corners, flat, values, order[even[order]], RIM, out)
    _fill(corners, flat, values, order, 0, out)  # what is drawn out gives way to what is there
    out[~parted(out[..., :3], out[..., 3], step)] = np.nan
    return out[..., :3], out[..., 3:]
