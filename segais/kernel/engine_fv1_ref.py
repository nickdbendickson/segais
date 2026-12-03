"""Minimal flat-bed first-order FV1 (HLLC) reference.

Ground-up. Solves the full shallow-water equations on a Cartesian grid
with a first-order HLLC Riemann solver. No subgrid. Optional Manning
friction (semi-implicit) for tighter comparisons against NIT.
"""
from __future__ import annotations

import numpy as np

G = 9.81


def _hllc(hl, hr, ul, ur, vl, vr):
    """HLLC flux, normal direction. Returns (f_h, f_hu, f_hv)."""
    cl = np.sqrt(G * np.maximum(hl, 0.0))
    cr = np.sqrt(G * np.maximum(hr, 0.0))
    sl = np.minimum(ul - cl, ur - cr)
    sr = np.maximum(ul + cl, ur + cr)

    fl_h = hl * ul
    fl_hu = hl * ul * ul + 0.5 * G * hl * hl
    fl_hv = hl * ul * vl
    fr_h = hr * ur
    fr_hu = hr * ur * ur + 0.5 * G * hr * hr
    fr_hv = hr * ur * vr

    denom = sr - sl
    safe = np.abs(denom) > 1e-14
    f_h = np.where(~safe, 0.5 * (fl_h + fr_h),
          np.where(sl >= 0, fl_h,
          np.where(sr <= 0, fr_h,
                   (sr * fl_h - sl * fr_h + sl * sr * (hr - hl)) / denom)))
    f_hu = np.where(~safe, 0.5 * (fl_hu + fr_hu),
           np.where(sl >= 0, fl_hu,
           np.where(sr <= 0, fr_hu,
                    (sr * fl_hu - sl * fr_hu + sl * sr * (hr * ur - hl * ul)) / denom)))
    f_hv = np.where(~safe, 0.5 * (fl_hv + fr_hv),
           np.where(sl >= 0, fl_hv,
           np.where(sr <= 0, fr_hv,
                    (sr * fl_hv - sl * fr_hv + sl * sr * (hr * vr - hl * vl)) / denom)))
    return f_h, f_hu, f_hv


def fv1_step(h, u, v, dx, dt, n=0.0):
    """One first-order FV1 step on a flat bed. h, u, v are cell-centred.

    n : Manning coefficient (0 = frictionless). Semi-implicit friction
    is applied after the hyperbolic update.
    Returns updated (h, u, v). Boundaries are reflecting walls.
    """
    ny, nx = h.shape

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
    u_new = np.divide(hu, h_new, out=np.zeros_like(hu), where=h_new > 1e-8)
    v_new = np.divide(hv, h_new, out=np.zeros_like(hv), where=h_new > 1e-8)

    # semi-implicit Manning friction
    if n > 0.0:
        speed = np.sqrt(u_new * u_new + v_new * v_new)
        denom = 1.0 + G * dt * n * n * speed / np.maximum(h_new, 1e-6) ** (4.0 / 3.0)
        u_new = u_new / denom
        v_new = v_new / denom

    return h_new, u_new, v_new
