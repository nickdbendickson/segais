"""Depression filling limited by depth, area and volume.

`priority_flood` is the improved Priority-Flood of Barnes, Lehman & Mulla (2014): cells are
visited from the boundary inward in order of spill elevation, and cells inside a depression
are taken from a plain queue. `filter_sinks` then fills only the depressions that are
small enough to be survey noise. Real ponds, wetlands and pits keep their storage, which
is what a sub-grid volume table needs.

The fill is 4-connected by default because the solver moves water across cell edges only.
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_N8 = _N4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def priority_flood(z: np.ndarray, valid: np.ndarray | None = None, conn: int = 4) -> np.ndarray:
    """Lowest surface >= z from which every valid cell drains to the edge of the data.

    Outlets are the raster edge and any valid cell beside an invalid one.
    """
    if conn not in (4, 8):
        raise ValueError("conn must be 4 or 8")
    z = np.asarray(z, float)
    ny, nx = z.shape
    ok = np.isfinite(z) if valid is None else (np.asarray(valid, bool) & np.isfinite(z))
    filled = np.where(ok, z, np.nan)
    closed = ~ok
    nb = _N4 if conn == 4 else _N8

    edge = np.zeros_like(ok)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    bad = ~ok
    near_bad = np.zeros_like(ok)
    near_bad[1:, :] |= bad[:-1, :]
    near_bad[:-1, :] |= bad[1:, :]
    near_bad[:, 1:] |= bad[:, :-1]
    near_bad[:, :-1] |= bad[:, 1:]
    seeds = ok & (edge | near_bad)

    heap = [(float(z[j, i]), int(j), int(i)) for j, i in zip(*np.nonzero(seeds))]
    heapq.heapify(heap)
    closed = closed | seeds
    closed_l = closed.tolist()
    fl = filled.tolist()
    zl = z.tolist()
    pit: deque = deque()
    push, pop = heapq.heappush, heapq.heappop
    while heap or pit:
        if pit:
            e, j, i = pit.popleft()
        else:
            e, j, i = pop(heap)
        for dj, di in nb:
            a, b = j + dj, i + di
            if a < 0 or b < 0 or a >= ny or b >= nx or closed_l[a][b]:
                continue
            closed_l[a][b] = True
            if zl[a][b] <= e:
                fl[a][b] = e
                pit.append((e, a, b))
            else:
                push(heap, (zl[a][b], a, b))
    return np.array(fl, float)


def label_regions(mask: np.ndarray, conn: int = 4) -> tuple[np.ndarray, int]:
    """Label connected True regions 1..n (0 elsewhere)."""
    mask = np.asarray(mask, bool)
    ny, nx = mask.shape
    lab = np.zeros(mask.shape, np.int64)
    nb = _N4 if conn == 4 else _N8
    todo = mask.tolist()
    n = 0
    for j, i in zip(*np.nonzero(mask)):
        j, i = int(j), int(i)
        if not todo[j][i]:
            continue
        n += 1
        todo[j][i] = False
        stack = [(j, i)]
        cells_j, cells_i = [], []
        while stack:
            cj, ci = stack.pop()
            cells_j.append(cj)
            cells_i.append(ci)
            for dj, di in nb:
                a, b = cj + dj, ci + di
                if 0 <= a < ny and 0 <= b < nx and todo[a][b]:
                    todo[a][b] = False
                    stack.append((a, b))
        lab[cells_j, cells_i] = n
    return lab, n


def depressions(z: np.ndarray, dx: float, valid: np.ndarray | None = None, conn: int = 4,
                tol: float = 1e-9):
    """Fill surface, depression labels and per-depression (area m2, max depth m, volume m3)."""
    filled = priority_flood(z, valid, conn)
    depth = np.where(np.isfinite(filled), filled - z, 0.0)
    lab, n = label_regions(depth > tol, conn)
    flat = lab.ravel()
    area = np.bincount(flat, minlength=n + 1).astype(float) * dx * dx
    volume = np.bincount(flat, weights=depth.ravel(), minlength=n + 1) * dx * dx
    dmax = np.zeros(n + 1)
    np.maximum.at(dmax, flat, depth.ravel())
    return filled, lab, area, dmax, volume


def filter_sinks(z: np.ndarray, dx: float, max_depth: float = 0.15, max_area: float = 10.0,
                 max_volume: float | None = None, keep: np.ndarray | None = None,
                 valid: np.ndarray | None = None, conn: int = 4, require: str = "any"):
    """Fill only the small depressions.

    A depression is filled when its maximum depth is below `max_depth` or its area is below
    `max_area` (`require="any"`), or when both hold (`require="all"`). `max_volume`, when
    given, is an upper bound that always applies. Depressions touching `keep` (a boolean
    mask of known water bodies or basins) are never filled.

    Returns (z_new, report). The report lists what was filled and what was kept.
    """
    if require not in ("any", "all"):
        raise ValueError('require must be "any" or "all"')
    filled, lab, area, dmax, volume = depressions(z, dx, valid, conn)
    n = len(area) - 1
    small_d = dmax < max_depth
    small_a = area < max_area
    pick = (small_d | small_a) if require == "any" else (small_d & small_a)
    if max_volume is not None:
        pick &= volume <= max_volume
    if keep is not None:
        hit = np.zeros(n + 1, bool)
        hit[np.unique(lab[np.asarray(keep, bool)])] = True
        pick &= ~hit
    pick[0] = False
    sel = pick[lab]
    z_new = np.where(sel, filled, z)
    kept = ~pick
    kept[0] = False
    report = {
        "depressions": int(n),
        "filled": int(pick.sum()),
        "kept": int(kept.sum()),
        "filled_volume_m3": float(volume[pick].sum()),
        "kept_volume_m3": float(volume[kept].sum()),
        "filled_cells": int(sel.sum()),
        "largest_filled_depth_m": float(dmax[pick].max()) if pick.any() else 0.0,
        "largest_filled_area_m2": float(area[pick].max()) if pick.any() else 0.0,
        "thresholds": {"max_depth_m": max_depth, "max_area_m2": max_area,
                       "max_volume_m3": max_volume, "require": require, "conn": conn},
    }
    return z_new, report
