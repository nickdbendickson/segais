"""Hydraulic connectivity for NIT faces.

Two levels:

1. face_wetted_area_connected — higher-sill test (conservative, fast).
2. face_wetted_area_traced   — path-tracing flood-fill on the fine DEM.
   A face segment carries flow when wet water reaches it on the upstream
   side (the cell with the higher surface) and stands above the segment's
   sill. The downstream side may be dry: that is how a dry cell gets wet.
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


def face_wetted_area_traced(eta_left, eta_right, dem_left, dem_right, dx_fine, axis="x",
                            crest=None):
    """Path-traced wetted face area.

    dem_left, dem_right : (r, r) fine beds of the two coarse cells that share
    the face. axis="x" is an east-west face (right column of the west cell,
    left column of the east cell). axis="y" is a north-south face (south row
    of the north cell, north row of the south cell).

    A segment counts when wet water reaches it on the upstream side, the cell with the
    higher surface (both sides when the surfaces are level). The downstream pixel may be
    dry, so water can enter a dry cell through a slot. Asking for wet water on both sides,
    as this function once did, left every dry cell dry for ever.
    The return is an area: sum of depth over the higher sill times dx_fine,
    not a wet length. crest, when given, is a minimum spill level for the whole face
    (a levee or road crest placed on the face by SegaisGrid, segais.grid).
    """
    seed_l = dem_left < eta_left
    seed_r = dem_right < eta_right
    reach_l = _flood(dem_left, eta_left, seed_l)
    reach_r = _flood(dem_right, eta_right, seed_r)

    if axis == "y":
        wet_l, wet_r = reach_l[-1, :], reach_r[0, :]
        z_face = np.maximum(dem_left[-1, :], dem_right[0, :])
    else:
        wet_l, wet_r = reach_l[:, -1], reach_r[:, 0]
        z_face = np.maximum(dem_left[:, -1], dem_right[:, 0])
    if eta_left > eta_right:
        face_wet = wet_l
    elif eta_right > eta_left:
        face_wet = wet_r
    else:
        face_wet = wet_l & wet_r
    if crest is not None:
        z_face = np.maximum(z_face, crest)
    eta_f = max(eta_left, eta_right)
    depth = np.maximum(eta_f - z_face, 0.0)
    return float(np.sum(np.where(face_wet, depth, 0.0)) * dx_fine)
