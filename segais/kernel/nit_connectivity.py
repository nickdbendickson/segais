"""Hydraulic connectivity for NIT faces.

Two levels:

1. face_wetted_area_connected — higher-sill test (conservative, fast).
2. face_wetted_area_traced   — path-tracing flood-fill on the fine DEM.
   A face segment is wet only if it is reachable from wet water on both
   sides of the interface. This is the full subgrid connectivity check.
"""
from __future__ import annotations

import numpy as np

from .nit_tables import face_wetted_area


def face_wetted_area_connected(eta_left, eta_right, faces, dx_fine):
    """Wetted face area, zeroed if the higher sill blocks both sides."""
    eta_f = max(eta_left, eta_right)
    z_max = float(np.max(faces))
    if z_max >= eta_left and z_max >= eta_right:
        return 0.0
    return face_wetted_area(eta_f, faces, dx_fine)


def _flood(dem, eta, start_mask):
    """4-connected flood-fill of cells where dem < eta, starting from start_mask.

    Returns a bool mask of reachable wet cells.
    """
    wet = dem < eta
    visited = np.zeros_like(wet, dtype=bool)
    stack = list(zip(*np.where(start_mask & wet)))
    while stack:
        j, i = stack.pop()
        if visited[j, i]:
            continue
        visited[j, i] = True
        for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nj, ni = j + dj, i + di
            if (0 <= nj < dem.shape[0] and 0 <= ni < dem.shape[1]
                    and wet[nj, ni] and not visited[nj, ni]):
                stack.append((nj, ni))
    return visited


def face_wetted_area_traced(eta_left, eta_right, dem_left, dem_right, dx_fine):
    """Path-traced wetted face area.

    dem_left, dem_right : (r, r) fine beds of the two coarse cells that share
    the face. The face is the right edge of dem_left / left edge of dem_right.

    A face segment is counted only if it is reachable from wet water on both
    sides. Returns the total wetted length * dx_fine.
    """
    r = dem_left.shape[0]
    # Seed from any wet cell in each coarse cell
    seed_l = np.zeros((r, r), dtype=bool)
    seed_l[dem_left < eta_left] = True
    seed_r = np.zeros((r, r), dtype=bool)
    seed_r[dem_right < eta_right] = True

    reach_l = _flood(dem_left, eta_left, seed_l)
    reach_r = _flood(dem_right, eta_right, seed_r)

    # Face is the shared edge: right column of left cell, left column of right cell
    face_wet = reach_l[:, -1] & reach_r[:, 0]
    # Higher-sill on the face itself
    z_face = np.maximum(dem_left[:, -1], dem_right[:, 0])
    eta_f = max(eta_left, eta_right)
    wet_len = np.sum(face_wet & (z_face < eta_f)) * dx_fine
    return float(wet_len)
