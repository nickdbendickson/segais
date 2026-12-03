"""Minimal NumPy reference for Nithila-style subgrid local-inertial.

Ground-up. Uses exact tables from nit_tables.py.
Local-inertial step with wetted face area in momentum and volume table in continuity.

Face area:
- default: higher-sill filter (face_wetted_area_connected)
- path=True: 4-connected flood-fill (face_wetted_area_traced)
"""
from __future__ import annotations

import numpy as np

from .nit_tables import cell_volume_ij, invert_eta_ij
from .nit_connectivity import face_wetted_area_connected, face_wetted_area_traced

G = 9.81


def _face_n(n, j, i, j2, i2):
    """Scalar Manning n, or the mean of the two coarse cells at a face."""
    if np.ndim(n) == 0:
        return float(n)
    return 0.5 * (float(n[j, i]) + float(n[j2, i2]))


def add_source_volume(eta, tables, sources, t, dt):
    """Add point-source volume. q is m²/s per unit width, as in the HYB deck.

    Volume added is q * dt * dx (the same conversion HYB uses). A negative
    ordinate cannot extract more than the water still in the cell.
    Returns the net volume added (m³).
    """
    dx = float(tables["dx"])
    ny, nx = eta.shape
    added = 0.0
    for j, i, series in sources:
        if not (0 <= j < ny and 0 <= i < nx):
            raise ValueError(f"source cell ({j}, {i}) is outside the grid")
        if hasattr(series, "times"):
            ts = np.asarray(series.times, float)
            vals = np.asarray(series.values, float)
        else:
            ts, vals = series
            ts = np.asarray(ts, float)
            vals = np.asarray(vals, float)
        q = float(np.interp(t + 0.5 * dt, ts, vals)) if ts.size else 0.0
        dV = q * dt * dx
        V = cell_volume_ij(float(eta[j, i]), j, i, tables)
        if V + dV < 0.0:
            dV = -V
        eta[j, i] = invert_eta_ij(V + dV, j, i, tables)
        added += dV
    return added


def nit_step(eta, qx, qy, tables, dt, n=0.05, path=False):
    """One local-inertial step.

    eta : (ny, nx) free-surface
    qx  : (ny, nx+1) x-discharge
    qy  : (ny+1, nx) y-discharge
    tables : from build_tables
    path : if True, use 4-connected flood-fill for face area
    """
    ny, nx = eta.shape
    dx = tables["dx"]
    dx_fine = tables["dx_fine"]
    faces_x = tables["faces_x"]
    faces_y = tables["faces_y"]
    dem_blocks = tables.get("dem_blocks")

    qx_new = np.zeros_like(qx)
    qy_new = np.zeros_like(qy)

    # x-momentum
    for j in range(ny):
        for i in range(nx - 1):
            if path and dem_blocks is not None:
                a = face_wetted_area_traced(
                    eta[j, i], eta[j, i + 1],
                    dem_blocks[j, i], dem_blocks[j, i + 1],
                    dx_fine, axis="x",
                )
            else:
                a = face_wetted_area_connected(
                    eta[j, i], eta[j, i + 1], faces_x[j, i + 1], dx_fine
                )
            if a <= 1e-9:
                continue
            h = a / dx
            slope = (eta[j, i + 1] - eta[j, i]) / dx
            q = qx[j, i + 1]
            nf = _face_n(n, j, i, j, i + 1)
            denom = 1.0 + G * dt * nf * nf * abs(q) / max(h, 1e-6) ** (7.0 / 3.0)
            qx_new[j, i + 1] = (q - dt * G * h * slope) / denom

    # y-momentum
    for j in range(ny - 1):
        for i in range(nx):
            if path and dem_blocks is not None:
                a = face_wetted_area_traced(
                    eta[j, i], eta[j + 1, i],
                    dem_blocks[j, i], dem_blocks[j + 1, i],
                    dx_fine, axis="y",
                )
            else:
                a = face_wetted_area_connected(
                    eta[j, i], eta[j + 1, i], faces_y[j + 1, i], dx_fine
                )
            if a <= 1e-9:
                continue
            h = a / dx
            slope = (eta[j + 1, i] - eta[j, i]) / dx
            q = qy[j + 1, i]
            nf = _face_n(n, j, i, j + 1, i)
            denom = 1.0 + G * dt * nf * nf * abs(q) / max(h, 1e-6) ** (7.0 / 3.0)
            qy_new[j + 1, i] = (q - dt * G * h * slope) / denom

    # continuity via volume
    eta_new = eta.copy()
    for j in range(ny):
        for i in range(nx):
            qx_l = qx_new[j, i] if i > 0 else 0.0
            qx_r = qx_new[j, i + 1] if i < nx - 1 else 0.0
            qy_b = qy_new[j, i] if j > 0 else 0.0
            qy_t = qy_new[j + 1, i] if j < ny - 1 else 0.0
            dV = -dt * ((qx_r - qx_l) + (qy_t - qy_b)) * dx
            V_old = cell_volume_ij(eta[j, i], j, i, tables)
            V_new = max(V_old + dV, 0.0)
            eta_new[j, i] = invert_eta_ij(V_new, j, i, tables)
    return eta_new, qx_new, qy_new


H_DRY = 1e-3
H_VEL = 0.01
H_CAP = 10.0


def depth_from_eta(eta, tables):
    """Depth above the lowest sub-cell. On r=1 that is the DEM bed."""
    return np.maximum(np.asarray(eta, float) - tables["zbed"], 0.0)


def cell_speed(eta, qx, qy, tables):
    """Faster-face speed, q / flow depth. Faces shallower than 1 cm are 0.

    Same publication rule as HYB maxVc: a thin face cannot publish a large
    velocity, and a cell takes the faster of its two faces on each axis.
    """
    eta = np.asarray(eta, float)
    dx = float(tables["dx"])
    dx_fine = float(tables["dx_fine"])
    ny, nx = eta.shape
    vx = np.zeros((ny, nx))
    vy = np.zeros((ny, nx))

    def _axis(el, er, faces, q):
        eta_f = np.maximum(el, er)
        zmax = faces.max(axis=-1)
        blocked = (zmax >= el) & (zmax >= er)
        h = np.maximum(eta_f[..., None] - faces, 0.0).sum(axis=-1) * dx_fine / dx
        h = np.where(blocked, 0.0, h)
        hf = np.minimum(h, H_CAP)
        out = np.zeros(q.shape, dtype=np.float64)
        np.divide(np.abs(q), hf, out=out, where=h >= H_VEL)
        return out

    if nx > 1:
        v = _axis(eta[:, :-1], eta[:, 1:], tables["faces_x"][:, 1:-1, :], qx[:, 1:-1])
        vx[:, :-1] = np.maximum(vx[:, :-1], v)
        vx[:, 1:] = np.maximum(vx[:, 1:], v)
    if ny > 1:
        v = _axis(eta[:-1, :], eta[1:, :], tables["faces_y"][1:-1, :, :], qy[1:-1, :])
        vy[:-1, :] = np.maximum(vy[:-1, :], v)
        vy[1:, :] = np.maximum(vy[1:, :], v)
    return np.hypot(vx, vy)


def _series_times(series):
    if hasattr(series, "times"):
        return np.asarray(series.times, float)
    return np.asarray(series[0], float)


def suggest_dt(eta, qx, qy, tables, cfl, dt_max, t, sources):
    """Local-inertial step: cfl * dx / max(sqrt(gh), face speed), and not past
    the next hydrograph ordinate. A dry grid uses dt_max.
    """
    h = depth_from_eta(eta, tables)
    hmax = float(h.max()) if h.size else 0.0
    signal = (G * hmax) ** 0.5 if hmax > H_DRY else 0.0
    if qx is not None and qy is not None and hmax > H_DRY:
        signal = max(signal, float(cell_speed(eta, qx, qy, tables).max()))
    dt = float(dt_max)
    dx = float(tables["dx"])
    if signal > 1e-9:
        dt = min(dt, float(cfl) * dx / signal)
    for item in sources or ():
        ts = _series_times(item[2])
        nxt = ts[ts > t + 1e-9]
        if nxt.size:
            dt = min(dt, float(nxt[0] - t))
    if not dt > 0.0:
        dt = min(float(dt_max), 1e-3)
    return dt
