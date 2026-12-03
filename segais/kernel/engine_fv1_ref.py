"""Minimal flat-bed first-order FV1 (HLLC) reference.

Ground-up. Solves the full shallow-water equations on a Cartesian grid
with a first-order HLLC Riemann solver. No subgrid. Optional Manning
friction (semi-implicit) for tighter comparisons against NIT.

Dry-face handling: a face with both sides dry (or wave-speed span near
zero) contributes zero flux, avoiding the divide-by-zero that previously
blew up on real topography.
"""
from __future__ import annotations

import numpy as np

G = 9.81
H_DRY = 1e-6


def _hllc(hl, hr, ul, ur, vl, vr):
    """HLLC flux, normal direction. Returns (f_h, f_hu, f_hv)."""
    hl = np.maximum(hl, 0.0)
    hr = np.maximum(hr, 0.0)
    dry = (hl < H_DRY) & (hr < H_DRY)

    cl = np.sqrt(G * hl)
    cr = np.sqrt(G * hr)
    sl = np.minimum(ul - cl, ur - cr)
    sr = np.maximum(ul + cl, ur + cr)

    fl_h = hl * ul
    fl_hu = hl * ul * ul + 0.5 * G * hl * hl
    fl_hv = hl * ul * vl
    fr_h = hr * ur
    fr_hu = hr * ur * ur + 0.5 * G * hr * hr
    fr_hv = hr * ur * vr

    denom = sr - sl
    safe = np.abs(denom) > 1e-12
    zero = dry | ~safe

    def pick(fl, fr, ql, qr):
        mid = (sr * fl - sl * fr + sl * sr * (qr - ql)) / np.where(safe, denom, 1.0)
        return np.where(zero, 0.0,
               np.where(sl >= 0, fl,
               np.where(sr <= 0, fr, mid)))

    return pick(fl_h, fr_h, hl, hr), pick(fl_hu, fr_hu, hl * ul, hr * ur), pick(fl_hv, fr_hv, hl * vl, hr * vr)


def fv1_step(h, u, v, dx, dt, n=0.0):
    """One first-order FV1 step on a flat bed. h, u, v are cell-centred.

    n : Manning coefficient (0 = frictionless). Semi-implicit friction
    is applied after the hyperbolic update.
    Returns updated (h, u, v). Boundaries are reflecting walls.
    """
    ny, nx = h.shape
    h = np.maximum(h, 0.0)

    def pad(a):
        p = np.zeros((ny + 2, nx + 2))
        p[1:-1, 1:-1] = a
        return p

    hp, up, vp = pad(h), pad(u), pad(v)
    up[:, 0] = -up[:, 1]
    up[:, -1] = -up[:, -2]
    vp[0, :] = -vp[1, :]
    vp[-1, :] = -vp[-2, :]
    hp[:, 0] = hp[:, 1]
    hp[:, -1] = hp[:, -2]
    hp[0, :] = hp[1, :]
    hp[-1, :] = hp[-2, :]

    fh = np.zeros((ny, nx + 1))
    fhu = np.zeros((ny, nx + 1))
    fhv = np.zeros((ny, nx + 1))
    for i in range(nx + 1):
        fh[:, i], fhu[:, i], fhv[:, i] = _hllc(
            hp[1:-1, i], hp[1:-1, i + 1],
            up[1:-1, i], up[1:-1, i + 1],
            vp[1:-1, i], vp[1:-1, i + 1],
        )

    gh = np.zeros((ny + 1, nx))
    ghu = np.zeros((ny + 1, nx))
    ghv = np.zeros((ny + 1, nx))
    for j in range(ny + 1):
        gh[j], ghv[j], ghu[j] = _hllc(
            hp[j, 1:-1], hp[j + 1, 1:-1],
            vp[j, 1:-1], vp[j + 1, 1:-1],
            up[j, 1:-1], up[j + 1, 1:-1],
        )

    h_new = h - (dt / dx) * ((fh[:, 1:] - fh[:, :-1]) + (gh[1:, :] - gh[:-1, :]))
    hu = h * u - (dt / dx) * ((fhu[:, 1:] - fhu[:, :-1]) + (ghu[1:, :] - ghu[:-1, :]))
    hv = h * v - (dt / dx) * ((fhv[:, 1:] - fhv[:, :-1]) + (ghv[1:, :] - ghv[:-1, :]))
    h_new = np.maximum(h_new, 0.0)
    # kill non-finite values
    bad = ~np.isfinite(h_new)
    h_new = np.where(bad, 0.0, h_new)
    u_new = np.divide(hu, h_new, out=np.zeros_like(hu), where=h_new > 1e-8)
    v_new = np.divide(hv, h_new, out=np.zeros_like(hv), where=h_new > 1e-8)
    u_new = np.where(np.isfinite(u_new), u_new, 0.0)
    v_new = np.where(np.isfinite(v_new), v_new, 0.0)

    if n > 0.0:
        speed = np.sqrt(u_new * u_new + v_new * v_new)
        denom = 1.0 + G * dt * n * n * speed / np.maximum(h_new, 1e-6) ** (4.0 / 3.0)
        u_new = u_new / denom
        v_new = v_new / denom

    return h_new, u_new, v_new
