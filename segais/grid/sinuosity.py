"""Channel sinuosity per coarse cell, for the NIT channel roughness.

A coarse cell routes water across its faces in straight lines at the valley slope. Where
the channel meanders inside the cells the real path is longer and flatter, so the model
over-conveys (van Ormondt et al. 2025, Eq. 26: Q_model / Q_true = sinuosity^1.5 for their
tables). Segais measures the sinuosity the grid cannot see and raises the cell's
roughness by it:

  1. Flow tree from the fine DEM: 8-connected Priority-Flood from the raster edge; each
     pixel drains to the neighbour that opened it (the lowest on sloping ground, toward
     the edge across flats and pits). Upstream area by summing down the tree.
  2. Channel pixels: upstream area >= channel_area (default 1 km2).
  3. For each channel pixel, walk downstream until the straight distance reaches
     chord_cells coarse cells (default 3); sinuosity = path length / the shortest
     8-connected path between the same two pixels (so a straight channel at any angle
     reads 1). Bends shorter than about three cells are ones the grid cannot draw.
  4. A cell's sinuosity is the mean over its main-stem pixels (upstream area at least
     half the largest in the cell), never below 1. Cells with no channel get 1.

The run multiplies Manning's n of each cell by sinuosity ** exponent (default 1.5, the
power in van Ormondt's Eq. 26). On the test meander (sinuosity 1.23, 2 m pixels) at 50 m
cells, where the grid cannot draw the bends (cell sinuosity about 1.1), exponent 1.5
brings the water-surface error to that of the straight channel (-0.06 m against the
analytic normal depth, from the pixel drawing of the section); exponent 1 leaves a third
of the error. At 20 m and 10 m cells the bends are mostly drawn, the measured sinuosity
is near 1 and the exponent hardly matters. The Absaraka dam break (arrival 30-50 min
early without it) is the independent check.
"""
from __future__ import annotations

import ctypes
import heapq
from pathlib import Path

import numpy as np

_LIB = None
_SRC = Path(__file__).resolve().parent / "cpu_flow.cpp"


def _lib():
    global _LIB
    if _LIB is None:
        from segais.kernel.cpu_backend import compile_cached
        lib = ctypes.CDLL(compile_cached("flow", str(_SRC), [str(_SRC)]))
        P = ctypes.POINTER
        lib.flow_tree8.argtypes = [P(ctypes.c_double), ctypes.c_int, ctypes.c_int,
                                   P(ctypes.c_int64), P(ctypes.c_double)]
        lib.chord_sinuosity.argtypes = [P(ctypes.c_int64), P(ctypes.c_uint8), ctypes.c_int,
                                        ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                        P(ctypes.c_double)]
        _LIB = lib
    return _LIB


_NB8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def flow_tree_py(z: np.ndarray):
    """(receiver index per pixel, -1 at outlets; upstream pixel count). NumPy/Python
    reference of the compiled flow_tree8."""
    z = np.asarray(z, float)
    ny, nx = z.shape
    zl = z.ravel().tolist()
    rec = [-1] * (ny * nx)
    closed = bytearray(ny * nx)
    heap = []

    def seed(j, i):
        k = j * nx + i
        if not closed[k]:
            closed[k] = 1
            heap.append((zl[k], k))
    for j in range(ny):
        seed(j, 0)
        seed(j, nx - 1)
    for i in range(nx):
        seed(0, i)
        seed(ny - 1, i)
    heapq.heapify(heap)
    order = []
    while heap:
        e, k = heapq.heappop(heap)
        order.append(k)
        j, i = divmod(k, nx)
        for dj, di in _NB8:
            a, b = j + dj, i + di
            if a < 0 or b < 0 or a >= ny or b >= nx:
                continue
            m = a * nx + b
            if closed[m]:
                continue
            closed[m] = 1
            rec[m] = k
            heapq.heappush(heap, (max(zl[m], e), m))
    acc = [1.0] * (ny * nx)
    for k in reversed(order):
        if rec[k] >= 0:
            acc[rec[k]] += acc[k]
    return np.array(rec, np.int64), np.array(acc).reshape(ny, nx)


def flow_tree(z: np.ndarray, backend: str = "auto"):
    """Compiled flow tree (falls back to Python when no compiler is found)."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    if backend != "python":
        try:
            lib = _lib()
        except Exception:
            if backend == "cpu":
                raise
        else:
            ny, nx = z.shape
            rec = np.empty(ny * nx, np.int64)
            acc = np.empty((ny, nx))
            P = ctypes.POINTER
            lib.flow_tree8(z.ctypes.data_as(P(ctypes.c_double)), ny, nx,
                           rec.ctypes.data_as(P(ctypes.c_int64)),
                           acc.ctypes.data_as(P(ctypes.c_double)))
            return rec, acc
    return flow_tree_py(z)


def _chord_py(rec, chan, ny, nx, dx, chord):
    sig = np.full(ny * nx, np.nan)
    recl = rec.tolist()
    for k in np.flatnonzero(chan.ravel()):
        j0, i0 = divmod(int(k), nx)
        path, m = 0.0, int(k)
        while recl[m] >= 0:
            n = recl[m]
            ja, ia = divmod(m, nx)
            jb, ib = divmod(n, nx)
            path += dx * (2.0 ** 0.5 if (ja != jb and ia != ib) else 1.0)
            m = n
            d = dx * float(((jb - j0) * (jb - j0) + (ib - i0) * (ib - i0)) ** 0.5)
            if d >= chord:
                aj, ai = abs(jb - j0), abs(ib - i0)
                sig[k] = path / (dx * (max(aj, ai) + (2.0 ** 0.5 - 1.0) * min(aj, ai)))
                break
    return sig.reshape(ny, nx)


def cell_sinuosity(z_fine: np.ndarray, dx_fine: float, r: int,
                   channel_area: float = 1.0e6, chord_cells: float = 3.0,
                   backend: str = "auto", tree=None) -> dict:
    """Sinuosity per coarse cell (>= 1) and what it was built from; see the module doc."""
    z = np.ascontiguousarray(z_fine, dtype=np.float64)
    ny, nx = z.shape
    rec, acc = tree if tree is not None else flow_tree(z, backend)
    chan = acc * dx_fine * dx_fine >= channel_area
    chord = chord_cells * r * dx_fine
    sig = None
    if backend != "python":
        try:
            lib = _lib()
        except Exception:
            if backend == "cpu":
                raise
        else:
            sig = np.empty((ny, nx))
            c8 = np.ascontiguousarray(chan, dtype=np.uint8)
            P = ctypes.POINTER
            lib.chord_sinuosity(np.ascontiguousarray(rec).ctypes.data_as(P(ctypes.c_int64)),
                                c8.ctypes.data_as(P(ctypes.c_uint8)), ny, nx, float(dx_fine),
                                float(chord), sig.ctypes.data_as(P(ctypes.c_double)))
    if sig is None:
        sig = _chord_py(rec, chan, ny, nx, float(dx_fine), chord)
    nyc, nxc = ny // r, nx // r

    def blocks(a):
        return a[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3).reshape(nyc, nxc, -1)
    A, S, C = blocks(acc), blocks(sig), blocks(chan)
    amax = np.where(C, A, 0.0).max(axis=-1)
    main = C & (A >= 0.5 * amax[..., None]) & np.isfinite(S)
    cnt = main.sum(axis=-1)
    tot = np.where(main, S, 0.0).sum(axis=-1)
    out = np.where(cnt > 0, np.maximum(tot / np.maximum(cnt, 1), 1.0), 1.0)
    return {"sinuosity": out, "channel_cells": int((cnt > 0).sum()),
            "mean_in_channel_cells": float(out[cnt > 0].mean()) if (cnt > 0).any() else 1.0,
            "max": float(out.max()), "channel_area_m2": channel_area, "chord_cells": chord_cells}
