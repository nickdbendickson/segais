"""What conditioning did to storage and connectivity, in the terms a sub-grid table uses."""
from __future__ import annotations

import numpy as np

from .crest import face_inverts
from .finegrid import FineGrid


def _blocks(z, grid: FineGrid):
    return z.reshape(grid.nyc, grid.r, grid.nxc, grid.r).transpose(0, 2, 1, 3).reshape(
        grid.nyc, grid.nxc, grid.r * grid.r)


def spill_level(z: np.ndarray, grid: FineGrid) -> np.ndarray:
    """Per coarse cell: the lowest level at which any of its four faces opens."""
    fx, fy = face_inverts(z, grid)
    return np.minimum(np.minimum(fx[:, :-1], fx[:, 1:]), np.minimum(fy[:-1, :], fy[1:, :]))


def dead_storage(z: np.ndarray, grid: FineGrid) -> np.ndarray:
    """Per coarse cell: volume held below the cell's lowest face (m3).

    Water below this level cannot leave the cell. Real ponds have it; survey pits and
    plugged channel faces add to it for no physical reason, and that part delays the flood
    front and removes water from the wave.
    """
    b = _blocks(np.where(np.isfinite(z), z, np.inf), grid)
    sp = spill_level(z, grid)
    d = np.maximum(sp[..., None] - b, 0.0)
    return np.where(np.isfinite(d), d, 0.0).sum(axis=-1) * grid.dx * grid.dx


def summary(z_before: np.ndarray, z_after: np.ndarray, grid: FineGrid,
            crest_x: np.ndarray | None = None, crest_y: np.ndarray | None = None) -> dict:
    """Volume moved, storage change per cell, trapped storage and table checks."""
    a2 = grid.dx * grid.dx
    ok = np.isfinite(z_before) & np.isfinite(z_after)
    dz = np.where(ok, z_after - z_before, 0.0)
    cut = float(abs(dz[dz < 0].sum()) * a2)
    fill = float(dz[dz > 0].sum() * a2)
    b0 = _blocks(np.where(ok, z_before, np.nan), grid)
    with np.errstate(invalid="ignore"):
        top = np.nanmax(b0, axis=-1)
        relief = np.nansum(top[..., None] - b0, axis=-1) * a2          # storage to the brim
    dcell = np.abs(_blocks(dz, grid)).sum(axis=-1) * a2
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(relief > 0, dcell / relief, 0.0)
    dead0 = dead_storage(z_before, grid)
    dead1 = dead_storage(z_after, grid)
    fx, fy = face_inverts(z_after, grid)
    zbed = _blocks(np.where(np.isfinite(z_after), z_after, np.inf), grid).min(axis=-1)
    low = np.minimum(np.minimum(fx[:, :-1], fx[:, 1:]), np.minimum(fy[:-1, :], fy[1:, :]))
    out = {
        "pixels_changed": int((np.abs(dz) > 1e-9).sum()),
        "pixels_changed_pct": float(100.0 * (np.abs(dz) > 1e-9).sum() / max(ok.sum(), 1)),
        "cut_volume_m3": cut,                 # storage added by lowering ground
        "fill_volume_m3": fill,               # storage removed by raising ground
        "largest_cell_storage_change_pct": float(100.0 * np.nanmax(rel)) if rel.size else 0.0,
        "cells_with_storage_change_over_5pct": int((rel > 0.05).sum()),
        "trapped_storage_before_m3": float(dead0.sum()),
        "trapped_storage_after_m3": float(dead1.sum()),
        "faces_below_cell_bed": int((low < zbed - 1e-9).sum()),     # must be 0
    }
    if crest_x is not None and crest_y is not None:
        out["faces_raised"] = int(np.isfinite(crest_x).sum() + np.isfinite(crest_y).sum())
    return out
