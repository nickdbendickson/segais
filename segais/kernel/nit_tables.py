"""Exact Nithila-style subgrid volume and face-area tables.

Ground-up. Matches Nithila Devi & Kuiry 2024 volume construction (Eq. 10)
and common-edge face idea (Eq. 11). Exact evaluation for auditability
(paper uses polynomial fits; exact tables are kept for auditability).

Volume:
    ∀ = sum max(η - z_sub, 0) * dx_sub**2

Wetted face area:
    A = sum max(η_face - z_max_k, 0) * dx_sub
where z_max_k is the higher of the two neighboring sub-cell beds along the interface.

Fine DEM blocks are retained so path-tracing connectivity can be applied.
"""
from __future__ import annotations

import numpy as np


def build_tables(dem_fine: np.ndarray, r: int, dx_fine: float,
                 crest_x: np.ndarray | None = None, crest_y: np.ndarray | None = None):
    """Build tables from a fine DEM.

    Returns a dict with volume tables (s, asub), face z_max arrays,
    and the fine DEM blocks (dem_blocks) for path tracing.

    crest_x and crest_y are optional minimum spill levels for the faces (-inf = none), as
    written by SegaisGrid (segais.grid): one level per face, (nyc, nxc + 1) and (nyc + 1, nxc), or
    one per sub-edge with a trailing axis of length r. Each sub-edge is raised to at least
    its crest level. The volume tables do not change.
    """
    nyf, nxf = dem_fine.shape
    if nyf % r or nxf % r:
        raise ValueError("fine dimensions must be divisible by r")
    nyc, nxc = nyf // r, nxf // r
    asub = float(dx_fine * dx_fine)
    dx = float(dx_fine * r)

    # dem[j, srow, i, scol]: the fine pixel at sub-row srow, sub-column scol of coarse cell (j, i)
    dem = dem_fine[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r)

    # Fine DEM blocks, one (r, r) block per coarse cell: (nyc, nxc, r, r)
    dem_blocks = dem.transpose(0, 2, 1, 3).copy()

    # sorted sub-elevations per coarse cell (low to high). The blocks must be gathered
    # first: flattening dem directly gave each cell the first r*r pixels along the fine
    # row instead of its own r x r block.
    s = np.sort(dem_blocks.reshape(nyc, nxc, r * r), axis=-1)
    zbed = s[..., 0].copy()

    # Common-edge face beds: higher of the two neighboring sub-edges
    faces_x = np.zeros((nyc, nxc + 1, r))
    faces_y = np.zeros((nyc + 1, nxc, r))

    # x-faces (vertical interfaces between coarse columns)
    for j in range(nyc):
        for i in range(nxc + 1):
            for srow in range(r):
                left = dem[j, srow, i - 1, -1] if i > 0 else dem[j, srow, 0, 0]
                right = dem[j, srow, i, 0] if i < nxc else dem[j, srow, -1, -1]
                faces_x[j, i, srow] = max(left, right)

    # y-faces (horizontal interfaces between coarse rows)
    for j in range(nyc + 1):
        for i in range(nxc):
            for scol in range(r):
                bot = dem[j - 1, -1, i, scol] if j > 0 else dem[0, 0, i, scol]
                top = dem[j, 0, i, scol] if j < nyc else dem[-1, -1, i, scol]
                faces_y[j, i, scol] = max(bot, top)

    for name, crest, faces in (("crest_x", crest_x, faces_x), ("crest_y", crest_y, faces_y)):
        if crest is None:
            continue
        crest = np.asarray(crest, float)
        if crest.shape == faces.shape[:2]:
            crest = np.repeat(crest[..., None], r, axis=-1)
        if crest.shape != faces.shape:
            raise ValueError(f"{name} is {crest.shape}; it must be {faces.shape[:2]} "
                             f"or {faces.shape}")
        np.maximum(faces, crest, out=faces)
        if name == "crest_x":
            crest_x = crest
        else:
            crest_y = crest

    return {
        "crest_x": crest_x,
        "crest_y": crest_y,
        "s": s,
        "zbed": zbed,
        "asub": asub,
        "dx": dx,
        "dx_fine": dx_fine,
        "r": r,
        "ny": nyc,
        "nx": nxc,
        "faces_x": faces_x,
        "faces_y": faces_y,
        "dem_blocks": dem_blocks,
    }


def cell_volume(eta, tables):
    """Wetted volume under free surface eta (paper Eq. 10).

    eta may be a scalar or an array broadcastable against the coarse grid.
    """
    eta = np.asarray(eta, float)
    s = tables["s"]
    return np.maximum(eta[..., None] - s, 0.0).sum(axis=-1) * tables["asub"]


def cell_volume_ij(eta_ij: float, j: int, i: int, tables) -> float:
    """Volume of a single coarse cell at elevation eta_ij."""
    s = tables["s"][j, i]
    return float(np.sum(np.maximum(eta_ij - s, 0.0)) * tables["asub"])


def invert_eta(V, tables, n_iter=24):
    """Recover eta from volume by bisection (exact inverse of cell_volume).

    Above the highest sub-cell the volume is linear in eta, so that range
    is closed analytically. The old bracket stopped at z_max + 1 m and
    deleted any deeper water.
    """
    V = np.asarray(V, float)
    s = tables["s"]
    zlo = tables["zbed"]
    ztop = s[..., -1]
    nsub = s.shape[-1]
    asub = float(tables["asub"])
    Vtop = np.maximum(ztop[..., None] - s, 0.0).sum(axis=-1) * asub
    above = (V > 0.0) & (V >= Vtop)
    eta_above = ztop + (V - Vtop) / (nsub * asub)
    active = (V > 0.0) & ~above
    lo = np.where(active, zlo, zlo).astype(float, copy=True)
    hi = np.where(active, ztop, zlo).astype(float, copy=True)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        Vm = cell_volume(mid, tables)
        lo = np.where(active & (Vm < V), mid, lo)
        hi = np.where(active & (Vm >= V), mid, hi)
    eta = 0.5 * (lo + hi)
    eta = np.where(V <= 0.0, zlo, eta)
    eta = np.where(above, eta_above, eta)
    return eta


def invert_eta_ij(V_ij: float, j: int, i: int, tables, n_iter=24) -> float:
    """Invert volume for a single coarse cell."""
    s = tables["s"][j, i]
    zlo = float(tables["zbed"][j, i])
    ztop = float(s[-1])
    if V_ij <= 0.0:
        return zlo
    asub = float(tables["asub"])
    nsub = int(s.size)
    Vtop = float(np.sum(np.maximum(ztop - s, 0.0)) * asub)
    if V_ij >= Vtop:
        return ztop + (V_ij - Vtop) / (nsub * asub)
    lo, hi = zlo, ztop
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        Vm = float(np.sum(np.maximum(mid - s, 0.0)) * asub)
        if Vm < V_ij:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def face_wetted_area(eta_face, faces, dx_fine):
    """Wetted face area given free-surface at the face and the face z_max array.

    faces : (r,) array of z_max along the interface
    """
    return float(np.sum(np.maximum(eta_face - faces, 0.0)) * dx_fine)
