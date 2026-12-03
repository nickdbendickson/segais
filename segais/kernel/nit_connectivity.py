"""Hydraulic connectivity for NIT faces.

A face is the common edge of two coarse cells, r sub-edges long, each sub-edge at the higher of
the two fine pixels that meet there (Nithila Devi and Kuiry 2024, Eq. 11). Face rules:

1. "subedge" (default) — each sub-edge carries the depth of the higher of the two cell
   surfaces above its own sill, max(eta_f - z_k, 0). A slot or channel through a bank conveys
   as soon as the water is above the slot. `face_depths`.
2. "sill" — the rule NIT used before 2026-12-03: the whole face stays shut until one cell's
   surface is above the face's HIGHEST sub-edge. A one-pixel slot through a bank never
   conveys until the bank overtops. Kept for comparisons.
3. path-traced (`--path`) — a 4-connected flood fill on the fine pixels, slow, NumPy only.
   With one water level per coarse cell every pixel below that level is wet, so the fill
   reaches every such pixel and the traced depths equal rule 1 (a test pins this). It stays
   as a cross-check of rule 1.
"""
from __future__ import annotations

import numpy as np

from .nit_tables import face_wetted_area


FACE_RULES = ("subedge", "sill")


def face_depths(eta_left, eta_right, faces, rule="subedge"):
    """Depth of water over each sub-edge of a face, (r,), under `rule` (see the module notes)."""
    faces = np.asarray(faces, float)
    if rule not in FACE_RULES:
        raise ValueError(f"face rule must be one of {FACE_RULES}, not {rule!r}")
    eta_f = max(eta_left, eta_right)
    if rule == "sill":
        z_max = float(np.max(faces))
        if z_max >= eta_left and z_max >= eta_right:
            return np.zeros_like(faces)
    return np.maximum(eta_f - faces, 0.0)


def face_wetted_area_connected(eta_left, eta_right, faces, dx_fine):
    """Wetted face area under the "sill" rule: zero until a surface tops the highest sub-edge."""
    return float(np.sum(face_depths(eta_left, eta_right, faces, "sill")) * dx_fine)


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
    """Path-traced wetted face area: the sum of `face_depths_traced` times dx_fine."""
    return float(np.sum(face_depths_traced(eta_left, eta_right, dem_left, dem_right, axis,
                                           crest)) * dx_fine)


def face_depths_traced(eta_left, eta_right, dem_left, dem_right, axis="x", crest=None):
    """Path-traced depth over each sub-edge of a face, (r,).

    dem_left, dem_right : (r, r) fine beds of the two coarse cells that share
    the face. axis="x" is an east-west face (right column of the west cell,
    left column of the east cell). axis="y" is a north-south face (south row
    of the north cell, north row of the south cell).

    A segment counts when wet water reaches it on the upstream side, the cell with the
    higher surface (both sides when the surfaces are level). The downstream pixel may be
    dry, so water can enter a dry cell through a slot. Asking for wet water on both sides,
    as this function once did, left every dry cell dry for ever.
    crest, when given, is a minimum spill level for the whole face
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
    return np.where(face_wet, depth, 0.0)
