"""Exact Nithila-style subgrid volume and face-area tables.

Ground-up. Matches Nithila Devi & Kuiry 2024 volume construction (Eq. 10)
and common-edge face idea (Eq. 11). Exact evaluation for auditability
(paper uses polynomial fits; this form is also what Boann's subli chose).

Volume:
    ∀ = sum max(η - z_sub, 0) * dx_sub**2

Wetted face area:
    A = sum max(η_face - z_max_k, 0) * dx_sub
where z_max_k is the higher of the two neighboring sub-cell beds along the interface.

Fine DEM blocks are retained so path-tracing connectivity can be applied.
"""
from __future__ import annotations

import numpy as np


def build_tables(dem_fine: np.ndarray, r: int, dx_fine: float):
    """Build tables from a fine DEM.

    Returns a dict with volume tables (s, asub), face z_max arrays,
    and the fine DEM blocks (dem_blocks) for path tracing.
    """
    nyf, nxf = dem_fine.shape
    if nyf % r or nxf % r:
        raise ValueError("fine dimensions must be divisible by r")
    nyc, nxc = nyf // r, nxf // r
    asub = float(dx_fine * dx_fine)
    dx = float(dx_fine * r)

    # sorted sub-elevations per coarse cell (low to high)
    dem = dem_fine[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r)
    s = np.sort(dem.reshape(nyc, nxc, r * r), axis=-1)
    zbed = s[..., 0].copy()

    # Fine DEM blocks for path tracing: (nyc, nxc, r, r)
    dem_blocks = dem.transpose(0, 2, 1, 3).copy()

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

    return {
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

    V must be broadcastable against the coarse grid.
    """
    V = np.asarray(V, float)
    s = tables["s"]
    zlo = tables["zbed"]
    zhi = s[..., -1] + 1.0
    lo = zlo.copy()
    hi = np.where(V > 0, zhi, zlo)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        Vm = cell_volume(mid, tables)
        lo = np.where(Vm < V, mid, lo)
        hi = np.where(Vm >= V, mid, hi)
    return 0.5 * (lo + hi)


def invert_eta_ij(V_ij: float, j: int, i: int, tables, n_iter=24) -> float:
    """Invert volume for a single coarse cell."""
    s = tables["s"][j, i]
    zlo = float(tables["zbed"][j, i])
    zhi = float(s[-1] + 1.0)
    if V_ij <= 0.0:
        return zlo
    lo, hi = zlo, zhi
    asub = tables["asub"]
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
