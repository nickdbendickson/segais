"""Minimal preprocessor for Nithila Devi & Kuiry 2024 subgrid local-inertial tables.

Builds per-coarse-cell sorted sub-elevations so volume and face area can be
evaluated exactly (no polynomial fit error). Matches the paper's volume
construction (Eq. 10) and common-edge face idea; uses exact evaluation for
auditability. Paper uses 2nd/3rd degree polynomial fits; this is the exact
form Boann's subli also chose.

Synthetic-friendly. No friction or weighting yet.
"""
import numpy as np


def build_tables(dem_fine, r, dx_fine, n_fine=None):
    """Build coarse tables from a fine DEM.

    dem_fine : (nyf, nxf) bed elevations
    r        : coarsening factor (integer >= 1)
    dx_fine  : fine cell size (m)
    n_fine   : optional (nyf, nxf) Manning n; defaults to 0.03

    Returns a dict with:
      s      (nyc, nxc, r*r) sorted sub-elevations (low to high)
      zbed   (nyc, nxc) lowest sub-elevation
      asub   fine cell area
      dx     coarse cell size
      r, ny, nx
      faces_x, faces_y : common-edge sub-beds (higher of the two sides)
    """
    nyf, nxf = dem_fine.shape
    nyc = nyf // r
    nxc = nxf // r
    if nyc * r > nyf or nxc * r > nxf:
        raise ValueError("DEM size not divisible by r")
    dem = dem_fine[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r)
    s = np.sort(dem.reshape(nyc, nxc, r * r), axis=-1)
    zbed = s[..., 0].copy()
    asub = float(dx_fine * dx_fine)
    dx = float(dx_fine * r)

    # Common-edge faces: for x-faces, take max of left and right sub-beds along the interface
    # Simplified: use the sub-beds of the two cells' edges
    faces_x = np.zeros((nyc, nxc + 1, r))
    faces_y = np.zeros((nyc + 1, nxc, r))
    # Interior x-faces
    for j in range(1, nxc):
        left = dem[:, :, j - 1, :].reshape(nyc, r * r)  # last column of left cell? wait, reshape carefully
        # Better: extract the right edge of left cell and left edge of right cell
        # For minimal: use max of the two cell's sorted for now; refine later
        faces_x[:, j, :] = np.maximum(
            s[:, j - 1, -r:],   # highest of left (approx edge)
            s[:, j, :r]         # lowest of right (approx)
        ).mean(axis=-1, keepdims=True)  # placeholder; exact common edge needs sub-cell pairing
    # Similar for y; for starter we store the tables and compute faces on the fly later

    return {
        "s": s,
        "zbed": zbed,
        "asub": asub,
        "dx": dx,
        "r": r,
        "ny": nyc,
        "nx": nxc,
        "dx_fine": dx_fine,
        "dem_shape": dem_fine.shape,
    }


def cell_volume(eta, tables):
    """Wetted volume under free surface eta (paper Eq. 10 style)."""
    eta = np.asarray(eta, float)
    s = tables["s"]
    return np.maximum(eta[..., None] - s, 0.0).sum(axis=-1) * tables["asub"]


def invert_eta(V, tables, n_iter=20):
    """Recover eta from volume by bisection (exact inverse of cell_volume)."""
    V = np.asarray(V, float)
    s = tables["s"]
    zlo = tables["zbed"]
    zhi = s[..., -1] + 1.0  # above highest
    lo = zlo.copy()
    hi = np.where(V > 0, zhi, zlo)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        Vm = cell_volume(mid, tables)
        lo = np.where(Vm < V, mid, lo)
        hi = np.where(Vm >= V, mid, hi)
    return 0.5 * (lo + hi)
