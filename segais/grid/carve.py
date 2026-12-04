"""One-pixel slots: culverts through embankments and plugs along a channel line.

A sub-grid volume table is the fine DEM integrated over the cell, so a wide burn adds
storage that is not there. A slot one pixel wide restores the connection and changes the
volume by (cut depth) x (one pixel) only. All edits here lower the ground and are returned
with their cut depth and volume so they can be logged.

Paths are found with Dijkstra's algorithm on the pixel graph, with the excavation needed
below a reference level as the cost, in the manner of least-cost breaching
(Lindsay & Dhun, 2015).
"""
from __future__ import annotations

import heapq

import numpy as np

_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _chain_index(chain):
    chain = np.asarray(chain, np.int64)
    if chain.ndim != 2 or chain.shape[1] != 2 or len(chain) < 2:
        raise ValueError("a chain needs at least two (row, col) pixels")
    if np.any(np.abs(np.diff(chain, axis=0)).sum(axis=1) != 1):
        raise ValueError("chain pixels must be edge-connected")
    return chain[:, 0], chain[:, 1]


def least_cost_chain(z: np.ndarray, start, end, level: float | None = None,
                     mask: np.ndarray | None = None, margin: int = 8,
                     step_cost: float = 1e-3) -> np.ndarray:
    """Edge-connected pixel chain from `start` to `end` that needs the least excavation.

    Entering a pixel costs max(z - level, 0) + step_cost. `level` defaults to the higher of
    the two end elevations, so ground already below it is free. The search stays inside
    `mask` when given, else inside the bounding box of the two ends grown by `margin`.
    """
    z = np.asarray(z, float)
    ny, nx = z.shape
    (sj, si), (ej, ei) = (int(start[0]), int(start[1])), (int(end[0]), int(end[1]))
    if level is None:
        level = max(z[sj, si], z[ej, ei])
    j0, j1 = max(0, min(sj, ej) - margin), min(ny, max(sj, ej) + margin + 1)
    i0, i1 = max(0, min(si, ei) - margin), min(nx, max(si, ei) + margin + 1)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if not (mask[sj, si] and mask[ej, ei]):
            raise ValueError("both ends must lie inside the mask")
        jj, ii = np.nonzero(mask)
        j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
    sub = z[j0:j1, i0:i1]
    cost_in = np.maximum(sub - level, 0.0) + step_cost
    cost_in = np.where(np.isfinite(sub), cost_in, np.inf)
    if mask is not None:
        cost_in = np.where(mask[j0:j1, i0:i1], cost_in, np.inf)
    cl = cost_in.tolist()
    my, mx = sub.shape
    best = [[np.inf] * mx for _ in range(my)]
    prev = {}
    s, e = (sj - j0, si - i0), (ej - j0, ei - i0)
    best[s[0]][s[1]] = 0.0
    heap = [(0.0, s[0], s[1])]
    while heap:
        d, j, i = heapq.heappop(heap)
        if (j, i) == e:
            break
        if d > best[j][i]:
            continue
        for dj, di in _N4:
            a, b = j + dj, i + di
            if 0 <= a < my and 0 <= b < mx:
                nd = d + cl[a][b]
                if nd < best[a][b]:
                    best[a][b] = nd
                    prev[(a, b)] = (j, i)
                    heapq.heappush(heap, (nd, a, b))
    if e != s and e not in prev:
        raise ValueError("no path between the two ends inside the search area")
    out = [e]
    while out[-1] != s:
        out.append(prev[out[-1]])
    out.reverse()
    return np.array(out, np.int64) + np.array([j0, i0])


def corridor(shape, chain, half_width: int) -> np.ndarray:
    """Pixels within `half_width` edge steps of a chain."""
    m = np.zeros(shape, bool)
    cj, ci = _chain_index(chain)
    m[cj, ci] = True
    for _ in range(int(half_width)):
        g = m.copy()
        g[1:, :] |= m[:-1, :]
        g[:-1, :] |= m[1:, :]
        g[:, 1:] |= m[:, :-1]
        g[:, :-1] |= m[:, 1:]
        m = g
    return m


def snap_to_low_ground(z: np.ndarray, chain, half_width: int) -> np.ndarray:
    """Move a mapped centreline onto the low ground beside it.

    Mapped stream lines are often a few pixels off the surveyed channel. The result is the
    least-cost chain inside the corridor, from the lowest pixel near the first vertex to the
    lowest pixel near the last, with height above the corridor minimum as the cost.
    """
    chain = np.asarray(chain, np.int64)
    m = corridor(z.shape, chain, half_width)

    def lowest_near(p):
        j0, j1 = max(0, p[0] - half_width), min(z.shape[0], p[0] + half_width + 1)
        i0, i1 = max(0, p[1] - half_width), min(z.shape[1], p[1] + half_width + 1)
        w = np.where(m[j0:j1, i0:i1] & np.isfinite(z[j0:j1, i0:i1]), z[j0:j1, i0:i1], np.inf)
        k = np.unravel_index(np.argmin(w), w.shape)
        return (j0 + k[0], i0 + k[1])

    zmin = float(np.nanmin(np.where(m, z, np.nan)))
    return least_cost_chain(z, lowest_near(chain[0]), lowest_near(chain[-1]), level=zmin,
                            mask=m, step_cost=1e-2)


def cut_slot(z: np.ndarray, chain, z_up: float | None = None, z_down: float | None = None,
             max_cut: float | None = None):
    """Cut a one-pixel slot along a chain, graded between the two end inverts.

    The inverts default to the ground at the chain ends (use surveyed culvert inverts when
    they are known). The slot only lowers ground. If the deepest cut exceeds `max_cut` the
    slot is refused and nothing changes: a cut that deep usually means the line is in the
    wrong place.

    Returns (z_new, record).
    """
    cj, ci = _chain_index(chain)
    zc = z[cj, ci]
    a = float(zc[0] if z_up is None else z_up)
    b = float(zc[-1] if z_down is None else z_down)
    target = np.linspace(a, b, len(zc))
    new = np.minimum(zc, target)
    cut = zc - new
    rec = {"pixels": int(len(zc)), "invert_start_m": a, "invert_end_m": b,
           "max_cut_m": float(cut.max()), "cut_pixels": int((cut > 0).sum())}
    if max_cut is not None and cut.max() > max_cut:
        rec["status"] = "refused"
        rec["reason"] = f"deepest cut {cut.max():.2f} m exceeds the {max_cut:.2f} m limit"
        return z, rec
    out = z.copy()
    out[cj, ci] = new
    rec["status"] = "cut"
    return out, rec


def clear_plugs(z: np.ndarray, chain, max_cut: float = 1.0, max_length_px: int | None = None,
                tol: float = 0.01):
    """Remove short rises along a channel line so the invert falls downstream.

    The reference profile is the greatest non-increasing profile that lies on or below the
    ground along the chain (the running minimum from the upstream end). Among profiles that
    only lower ground and never rise downstream it needs the least excavation. A run of
    pixels standing above it by more than `tol` is a plug. A plug is cut down to the
    reference when its height is within `max_cut` (and its length within `max_length_px`);
    a larger one is left in place and reported, because it is more likely a real control
    (a riffle, a weir, a road without a mapped culvert) than survey noise.

    The chain must run upstream to downstream. If the last pixel is higher than the first,
    the chain is reversed.

    Returns (z_new, record).
    """
    cj, ci = _chain_index(chain)
    zc = z[cj, ci]
    flipped = bool(zc[-1] > zc[0])
    if flipped:
        cj, ci, zc = cj[::-1], ci[::-1], zc[::-1]
    ref = np.minimum.accumulate(zc)
    excess = zc - ref
    is_plug = excess > tol
    new = zc.copy()
    cut_n = left_n = 0
    worst_left = 0.0
    edges = np.flatnonzero(np.diff(np.concatenate([[False], is_plug, [False]]).astype(np.int8)))
    for a, b in zip(edges[0::2], edges[1::2]):
        height = float(excess[a:b].max())
        too_long = max_length_px is not None and (b - a) > max_length_px
        if height <= max_cut and not too_long:
            new[a:b] = ref[a:b]
            cut_n += 1
        else:
            left_n += 1
            worst_left = max(worst_left, height)
    out = z.copy()
    out[cj, ci] = new
    cut = zc - new
    rec = {"pixels": int(len(zc)), "reversed": flipped, "plugs_cut": cut_n,
           "plugs_left": left_n, "largest_plug_left_m": worst_left,
           "max_cut_m": float(cut.max()), "cut_pixels": int((cut > 0).sum()),
           "status": "cut" if cut_n else "unchanged"}
    return out, rec
