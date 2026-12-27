"""Integers for the nodes of a graph from what its links ask for.

Every link (a, b, d, w) wants x[b] - x[a] = d and complains with weight w if it is not so.
A few links are wrong, so the least total complaint is searched:

`merge`   joins nodes greedily, those with the clearest links first. Fast, good, not the best.
`improve` moves whole regions, chosen by minimum cuts, as long as that helps. With the complaint
          w |x[b] - x[a] - d| no better numbers exist after it: that sum is convex, so an answer
          that no move by one improves is a best one.
`polish`  gives every single node the number most of its links ask for.
"""

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import mincut

SPAN = 4096  # differences between clusters are kept below half of this
FINE = 64  # weights are counted in such parts of one when regions are cut
STEPS = (16, 4, 1)  # by how much regions are moved: far ones are brought near first, to save time


@nb.njit(cache=True)
def _add_equal(key, w):
    n = 0
    for i in range(len(key)):
        if n and key[i] == key[n - 1]:
            w[n - 1] += w[i]
        else:
            key[n], w[n] = key[i], w[i]
            n += 1
    return n


def bundle(u, v, d, w, count):
    """Links between clusters: u < v, sorted, equal (u, v, d) added up, links inside dropped."""
    k = u != v
    u, v, d, w = u[k], v[k], d[k], w[k]
    swap = u > v
    key = np.where(swap, v, u) * count + np.where(swap, u, v)
    key = key * SPAN + np.where(swap, -d, d) + SPAN // 2
    order = np.argsort(key, kind="stable")
    key, w = key[order], w[order]
    n = _add_equal(key, w)
    pair = key[:n] // SPAN
    return pair // count, pair % count, key[:n] % SPAN - SPAN // 2, w[:n].copy()


@nb.njit(cache=True)
def _renumbered(u, v, d, w, new, shift, joined, count):
    """The keys, see `bundle`, and weights of bundled links after clusters were joined: those between two clusters
    that stayed as they were, still in order, and the others, in the order they had."""
    same, same_w = np.empty(len(u), np.int64), np.empty(len(u))
    other, other_w, m, n = np.empty(len(u), np.int64), np.empty(len(u)), 0, 0
    for i in range(len(u)):
        p, q, step = new[u[i]], new[v[i]], d[i] - (shift[v[i]] - shift[u[i]])
        if p == q:
            continue
        if p > q:
            p, q, step = q, p, -step
        key = (p * count + q) * SPAN + step + SPAN // 2
        if joined[p] or joined[q]:
            other[n], other_w[n] = key, w[i]
            n += 1
        else:
            same[m], same_w[m] = key, w[i]
            m += 1
    return same[:m], same_w[:m], other[:n], other_w[:n]


@nb.njit(cache=True)
def _side_by_side(one, one_w, two, two_w, count):
    """Two sets of links in order, given by their keys, as one. No key is in both."""
    n = len(one) + len(two)
    u, v, d, w = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n)
    i = j = 0
    for k in range(n):
        if j == len(two) or (i < len(one) and one[i] < two[j]):
            key, w[k] = one[i], one_w[i]
            i += 1
        else:
            key, w[k] = two[j], two_w[j]
            j += 1
        pair = key // SPAN
        u[k], v[k], d[k] = pair // count, pair % count, key % SPAN - SPAN // 2
    return u, v, d, w


def rebundle(u, v, d, w, new, shift, count):
    """What `bundle` makes of links that were bundled before clusters were joined.

    new: number of the cluster in which each one is now, rising among those that were joined to none;
    shift: by how much its nodes moved. Only links of joined clusters have to be sorted again.
    """
    joined = np.bincount(new, minlength=count) > 1
    same, same_w, key, w = _renumbered(u, v, d, w, new, shift, joined, count)
    order = np.argsort(key, kind="stable")
    key, w = key[order], w[order]
    n = _add_equal(key, w)
    return _side_by_side(same, same_w, key[:n], w[:n], count)


@nb.njit(cache=True)
def _clearest(u, v, w, count):
    """For each cluster its clearest neighbour: margin of the best difference over the second."""
    top, who, how = np.zeros(count), np.full(count, -1, np.int64), np.zeros(count, np.int64)
    i = 0
    while i < len(u):
        j, best, second, link = i, 0.0, 0.0, i
        while j < len(u) and u[j] == u[i] and v[j] == v[i]:
            if w[j] > best:
                best, second, link = w[j], best, j
            elif w[j] > second:
                second = w[j]
            j += 1
        if best > second:
            # equal margins are ranked the same way from both ends
            margin = (best - second) * (1 + 1e-6 * (((u[i] * 1000003) ^ (v[i] * 10007)) % 4096))
            for p, q in ((u[i], v[i]), (v[i], u[i])):
                if margin > top[p]:
                    top[p], who[p], how[p] = margin, q, link
        i = j
    return top, who, how


def merge(n, a, b, d, w, ratio=0.6):
    """Greedy numbers. Returns cluster and x per node, and the clusters after each round."""
    cluster, x, count = np.arange(n), np.zeros(n, np.int64), n
    u, v, d, w = bundle(a, b, d.astype(np.int64), w.astype(float), n)
    rounds, level = [], np.inf
    while len(u):
        top, who, how = _clearest(u, v, w, count)
        best = top.max()
        if best <= 0:
            break
        if not (top >= level).any():
            level = best * ratio
        itself = np.arange(count)
        go = (who >= 0) & (top >= level)
        parent, shift = np.where(go, who, itself), np.zeros(count, np.int64)
        shift[go] = np.where(v[how[go]] == itself[go], d[how[go]], -d[how[go]])
        root = go & (parent[parent] == itself) & (itself < parent)
        parent[root], shift[root] = itself[root], 0
        while (parent[parent] != parent).any():
            shift, parent = shift + shift[parent], parent[parent]
        number = np.cumsum(parent == itself) - 1
        x += shift[cluster]
        cluster = number[parent[cluster]]
        count = int(number[-1]) + 1
        rounds.append(cluster)
        u, v, d, w = rebundle(u, v, d, w, number[parent], shift, count)
    return cluster, x, rounds


@nb.njit(cache=True)
def _vote(start, other, want, w, x, order):
    """Give the listed nodes the number most of the weight of their links asks for."""
    gained = 0.0
    value, total = np.empty(SPAN, np.int64), np.empty(SPAN)
    for c in order:
        n, stay = 0, 0.0
        for e in range(start[c], start[c + 1]):
            s = want[e] + x[other[e]] - x[c]
            if s == 0:
                stay += w[e]
                continue
            for t in range(n):
                if value[t] == s:
                    total[t] += w[e]
                    break
            else:
                if n < SPAN:
                    value[n], total[n] = s, w[e]
                    n += 1
        if n:
            t = np.argmax(total[:n])
            if total[t] > stay + 1e-9:
                x[c] += value[t]
                gained += total[t] - stay
    return gained


@nb.njit(cache=True)
def _ends(u, v, d, w, count):
    """The links of each cluster one after the other: where they begin, the other end, difference and weight.

    Those come first in which the cluster is the second one.
    """
    start = np.zeros(count + 1, np.int64)
    for i in range(len(u)):
        start[u[i] + 1] += 1
        start[v[i] + 1] += 1
    for c in range(count):
        start[c + 1] += start[c]
    place = start[:-1].copy()
    other, want, weight = np.empty(2 * len(u), np.int64), np.empty(2 * len(u), np.int64), np.empty(2 * len(u))
    for here, there, sign in ((v, u, 1), (u, v, -1)):
        for i in range(len(u)):
            k = place[here[i]]
            other[k], want[k], weight[k] = there[i], sign * d[i], w[i]
            place[here[i]] += 1
    return start, other, want, weight


def polish(x, a, b, d, w, cluster=None, free=None, sweeps=20):
    """Move clusters (or single nodes), those marked in `free`, one by one while it helps."""
    if cluster is None:
        cluster = np.arange(len(x))
    count = int(cluster.max()) + 1
    u, v, r, w = bundle(cluster[a], cluster[b], d - (x[b] - x[a]), w.astype(float), count)
    start, other, want, w = _ends(u, v, r, w, count)
    moved = np.zeros(count, np.int64)
    nodes = np.arange(count) if free is None else np.flatnonzero(free)
    nodes = np.random.default_rng(0).permutation(nodes)
    for _ in range(sweeps):
        if _vote(start, other, want, w, moved, nodes) <= 0:
            break
    x += moved[cluster]


def _best_move(count, u, v, r, w, by, firm):
    """The set of clusters whose shift by `by` lowers the sum of w |r| the most.

    firm: cluster, r and weight of the links to clusters that never move.
    """
    size = abs(by)
    near = np.minimum(np.abs(r), size)
    pull = w * near * np.sign(r) * np.sign(by)
    node, left, hold = firm
    change = hold * (np.abs(left - by) - np.abs(left))
    price = np.bincount(u, pull, count) - np.bincount(v, pull, count) + np.bincount(node, change, count)
    price = np.round(price * FINE).astype(np.int64)
    if not (price < 0).any():
        return np.zeros(count, bool)
    k = near < size
    hold = np.round((w * (size - near))[k] * FINE).astype(np.int64)
    return mincut.source_side(*mincut.arcs(u[k], v[k], hold, count), -price)


def _together(count, u, v, r, w, firm, rounds=12, least=0.97):
    """Clusters that can be moved as one without missing the best move.

    A satisfied link that weighs at least as much as all other links of one of its ends together
    holds: whatever the others gain when that end moves alone, this one loses.
    """
    label = np.arange(count)
    for _ in range(rounds):
        total = np.bincount(u, w, count) + np.bincount(v, w, count) + np.bincount(label[firm[0]], firm[2], count)
        tied = r == 0
        a, b = np.concatenate([u[tied], v[tied]]), np.concatenate([v[tied], u[tied]])
        holds = 2 * np.tile(w[tied], 2) >= total[a]
        links = sp.coo_matrix((np.ones(holds.sum(), np.int8), (a[holds], b[holds])), (count, count))
        fewer, part = connected_components(links, directed=False)
        if fewer == count:
            break
        part = part.astype(np.int64)
        label, (u, v, r, w) = part[label], bundle(part[u], part[v], r, w, fewer)
        count, before = fewer, count
        if count > least * before:
            break
    return count, label, (u, v, r, w)


def groups(x, a, b, d, region, ties):
    """Nodes of one region that satisfied links marked in `ties` hold together."""
    held = ties & (x[b] - x[a] == d) & (region[a] == region[b])
    links = sp.coo_matrix((np.ones(held.sum(), np.int8), (a[held], b[held])), (len(x), len(x)))
    count, group = connected_components(links, directed=False)
    return count, group.astype(np.int64)


def improve(y, u, v, d, w, firm=None, steps=STEPS):
    """Move clusters while it helps. The links have to be bundled.

    firm: more links, to clusters that stay: cluster here, the number the link wants for it, weight
    """
    node, number, hold = firm or (np.zeros(0, np.int64),) * 2 + (np.zeros(0),)
    left = number - y[node]
    count, label, (u, v, r, w) = _together(len(y), u, v, d - (y[v] - y[u]), w, (node, left, hold))
    node, moved = label[node], np.zeros(count, np.int64)
    complaint = lambda x: (w * np.abs(r - (x[v] - x[u]))).sum() + (hold * np.abs(left - x[node])).sum()
    cost = complaint(moved)
    for by in steps:
        idle = 0
        while idle < 2:
            now = (node, left - moved[node], hold)
            z = moved + by * _best_move(count, u, v, r - (moved[v] - moved[u]), w, by, now)
            new = complaint(z)
            if new < cost - 0.5:
                moved, cost, idle = z, new, 0
            else:
                by, idle = -by, idle + 1
    y += moved[label]


def improve_part(u, v, r, w, first, last):
    """Shifts for the clusters from first to last - 1 while all others stay as they are.

    r: what each link asks for beyond the present numbers. Links between others may be missing.
    """
    here, there = (u >= first) & (u < last), (v >= first) & (v < last)
    y = np.zeros(last - first, np.int64)
    k, out, back = here & there, here & ~there, there & ~here
    firm = [np.concatenate(both) for both in ((u[out], v[back]), (-r[out], r[back]), (w[out], w[back]))]
    improve(y, *bundle(u[k] - first, v[k] - first, r[k], w[k], len(y)), (firm[0] - first, *firm[1:]))
    return y


def cut(x, a, b, d, w, region, ties):
    """Move whole groups of nodes while it helps."""
    count, group = groups(x, a, b, d, region, ties)
    y = np.zeros(count, np.int64)
    improve(y, *bundle(group[a], group[b], d - (x[b] - x[a]), w.astype(float), count))
    x += y[group]


def regions(points, size, shift=0.0):
    """Number of the cubic cell of each point."""
    cell = np.floor((points + shift) / size).astype(np.int64)
    cell -= cell.min(0)
    n = cell.max(0) + 1
    return (cell[:, 0] * n[1] + cell[:, 1]) * n[2] + cell[:, 2]


def solve(points, a, b, d, w, ties, cells=(256.0, 192.0, 128.0, 96.0)):
    """All steps for nodes that fit in memory. Returns x and the connected component of each node.

    ties: links that may hold a group together when it is moved, see `cut`
    cells: size of the groups in each round of cuts
    """
    n = len(points)
    _, component = connected_components(sp.coo_matrix((np.ones(len(a), np.int8), (a, b)), (n, n)), False)
    used = np.zeros(n, bool)
    used[a] = used[b] = True
    x = np.zeros(n, np.int64)
    if len(a):
        number = np.cumsum(used) - 1
        a, b, p = number[a], number[b], points[used]
        _, y, rounds = merge(len(p), a, b, d, w)
        last = 0
        for clusters in reversed(rounds):  # from few large clusters to many small ones
            size = clusters.max() + 1
            if size > 1.6 * last:
                polish(y, a, b, d, w, clusters)
                last = size
        polish(y, a, b, d, w)
        for q, size in enumerate(cells):
            cut(y, a, b, d, w, regions(p, size, size * q * np.array([0.37, 0.61, 0.23])), ties)
            polish(y, a, b, d, w)
        x[used] = y
    return x, component


def complaint(x, a, b, d, w):
    return float(w[x[b] - x[a] != d].sum())
