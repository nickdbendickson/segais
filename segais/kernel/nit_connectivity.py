"""Hydraulic connectivity for NIT faces.

A face is the common edge of two coarse cells, r sub-edges long, each sub-edge at the higher of
the two fine pixels that meet there (Nithila Devi and Kuiry 2024, Eq. 11). Face rules:

1. "slope" (default since 2026-12-04) — "subedge" with the face level lowered by half the
   fall of the mean bed from the upstream cell to the downstream one, never below the mean
   of the two surfaces (`face_drop`; 0 when the flow runs uphill or across flat ground). A level-pool cell on a slope holds one level
   for the whole cell, but at its downstream face the real surface is lower by about half
   the cell's fall, so "subedge" overstates the face depth by S*dx/2 and conveys too fast
   (a steep ravine filled up to 1.2 h early at 16 m cells). On flat ground the two agree.
1b. "subedge" — each sub-edge carries the depth of the higher of the two cell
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


FACE_RULES = ("subedge", "sill", "slope")


def face_drop(eta_left, eta_right, zmean_left, zmean_right):
    """How far the "slope" rule lowers a face below the higher surface (m), >= 0.

    Half the fall of the mean bed from the upstream cell (the higher surface; left on a
    tie) to the downstream one, capped at half the surface difference so the face level
    never drops below the mean of the two surfaces. Works on scalars or arrays.
    """
    el, er = np.asarray(eta_left, float), np.asarray(eta_right, float)
    zl, zr = np.asarray(zmean_left, float), np.asarray(zmean_right, float)
    d = np.where(el >= er, 0.5 * (zl - zr), 0.5 * (zr - zl))
    cap = 0.5 * np.abs(el - er)
    d = np.where(d > cap, cap, d)
    return np.where(d > 0.0, d, 0.0)


def strip_hk(faces, blk_l, blk_r, r, axis, eta_left, eta_right, lin):
    """Bottleneck (mean depth, mean depth^(5/3)) for the "strip" face rules, or None if dry.

    Reference for cpu_kernels_nit.strip_hk (van Ormondt et al. 2025): the conveyance of the
    box between the two cell centres, taken as the smallest-k of three pieces — the face line
    and the two half-boxes (upstream and downstream of the face). "strip" (lin=False) holds
    the higher surface over the box; "strip_lin" (lin=True) lets it fall linearly between the
    cell centres. blk_l, blk_r are the (r, r) fine beds of the two cells ([row][col]); axis 0
    is an x-face (flow along columns), axis 1 a y-face (flow along rows).
    """
    faces = np.asarray(faces, float)
    nedge = faces.shape[0]
    eta_u = max(float(eta_left), float(eta_right))
    d = np.maximum(eta_u - faces, 0.0)
    h = float(d.sum()) / nedge
    k = float((d ** (5.0 / 3.0)).sum()) / nedge
    if not (k > 0.0):
        return None
    half = 0.5 * r
    for side in (0, 1):
        blk = blk_l if side == 0 else blk_r
        sa = 0.0
        sb = 0.0
        cnt = 0
        for c in range(r):
            p = c + 0.5                                  # pixel centre along the flow
            if (p < half) if side == 0 else (p > half):
                continue
            tpos = (p - half) / r if side == 0 else (half + p) / r
            lev = (eta_left + (eta_right - eta_left) * tpos) if lin else eta_u
            for l in range(r):
                z = blk[l, c] if axis == 0 else blk[c, l]
                dd = lev - z
                if dd > 0.0:
                    sa += dd
                    sb += dd ** (5.0 / 3.0)
                cnt += 1
        if cnt == 0:
            continue
        kk = sb / cnt
        if kk < k:
            k = kk
            h = sa / cnt
    if not (k > 0.0) or not (h > 0.0):
        return None
    return h, k


def face_depths(eta_left, eta_right, faces, rule="subedge", zmean_left=None, zmean_right=None,
                drop_scale=1.0):
    """Depth of water over each sub-edge of a face, (r,), under `rule` (see the module notes).

    "slope" needs the two cells' mean beds (nit_tables.zmean); without them it is "subedge".
    drop_scale (0..1) multiplies the "slope" drop (the bed-slope gate, engine_nit_ref
    slope_gate); 1 is the plain rule."""
    faces = np.asarray(faces, float)
    if rule not in FACE_RULES:
        raise ValueError(f"face rule must be one of {FACE_RULES}, not {rule!r}")
    eta_f = max(eta_left, eta_right)
    if rule == "slope" and zmean_left is not None:
        drop = float(face_drop(eta_left, eta_right, zmean_left, zmean_right))
        eta_f -= drop if drop_scale == 1.0 else drop_scale * drop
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
