#!/usr/bin/env python3
"""Analytic references and regression guards for the NIT Froude cap.

Public nit_step(..., froude_max=) API, face_rule="slope", friction="compound".

Cases:
  - Ritter dry-bed dam break (frictionless): the cap retards the front.
  - Stoker wet-bed dam break (exact shock speed): Fr=1 leaves the toe, Fr=0.8 retards it.
  - MacDonald steady uniform flow, DRIVEN with the design discharge by holding the
    normal-depth head at both ends: the cap is idle on a true normal flow.

The dam-break cases are relative comparisons (the base scheme is dissipative, so the
absolute front lags the analytic tip); the asserted guards are the ordering with cap
strength and the cap's idleness on a genuine normal flow, not absolute analytic error.
"""
from __future__ import annotations

import numpy as np

from segais.kernel.engine_nit_ref import nit_step
from segais.kernel.nit_tables import build_tables

G = 9.81


def _brentq(f, a, b, tol=1e-8, maxiter=100):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("root not bracketed")
    for _ in range(maxiter):
        m = 0.5 * (a + b)
        fm = f(m)
        if abs(fm) < tol or abs(b - a) < tol:
            return m
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


def make_flat_channel(nx: int, ny: int = 1, dx: float = 10.0, r: int = 4,
                      z: float = 0.0) -> tuple:
    dem = np.full((ny * r, nx * r), z, dtype=float)
    tables = build_tables(dem, r, dx / r)
    return tables, dx


def run_1d(tables, eta0, n_steps: int, dt: float, froude_max: float,
           n: float = 0.0) -> np.ndarray:
    ny, nx = eta0.shape
    eta = eta0.copy()
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    for _ in range(n_steps):
        eta, qx, qy = nit_step(eta, qx, qy, tables, dt,
                               n=n, face_rule="slope", friction="compound",
                               froude_max=froude_max)
    return eta


def ritter_front(h0: float, t: float) -> float:
    return 2.0 * np.sqrt(G * h0) * t


def measure_front(eta: np.ndarray, zbed: float, dx: float, h_thresh: float = 1e-3) -> float:
    h = eta[0] - zbed
    wet = np.where(h > h_thresh)[0]
    if len(wet) == 0:
        return 0.0
    return (wet[-1] + 0.5) * dx


def stoker_shock_speed(h_l: float, h_r: float) -> tuple:
    """Exact Stoker wet-bed shock speed and intermediate depth (s, h_m)."""
    c_l = np.sqrt(G * h_l)

    def f(h_m):
        # rarefaction left + shock right
        return (h_m - h_r) * np.sqrt(0.5 * G * (1.0 / h_m + 1.0 / h_r)) - 2.0 * (c_l - np.sqrt(G * h_m))

    h_m = _brentq(f, h_r + 1e-6, h_l - 1e-6)
    u_m = 2.0 * (c_l - np.sqrt(G * h_m))
    s = h_m * u_m / (h_m - h_r)
    return float(s), float(h_m)


def case_ritter(nx: int = 400, dx: float = 2.5, h0: float = 1.0,
                t_end: float = 30.0, dt: float = 0.02) -> dict:
    tables, dx = make_flat_channel(nx, dx=dx)
    eta0 = np.zeros((1, nx))
    n_res = nx // 2
    eta0[0, :n_res] = h0
    n_steps = int(t_end / dt)

    results = {}
    for fr in (0.0, 1.0, 0.8):
        eta = run_1d(tables, eta0, n_steps, dt, froude_max=fr, n=0.0)
        front = measure_front(eta, 0.0, dx)
        analytic = ritter_front(h0, t_end)
        front_from_dam = front - (n_res * dx)
        results[fr] = {
            "front_m": front_from_dam,
            "analytic_m": analytic,
            "error_m": front_from_dam - analytic,
            "rel_error": (front_from_dam - analytic) / analytic,
        }
    return results


def case_stoker(nx: int = 400, dx: float = 2.5, h_l: float = 1.0, h_r: float = 0.1,
                t_end: float = 20.0, dt: float = 0.02) -> dict:
    tables, dx = make_flat_channel(nx, dx=dx)
    eta0 = np.zeros((1, nx))
    n_res = nx // 2
    eta0[0, :n_res] = h_l
    eta0[0, n_res:] = h_r
    n_steps = int(t_end / dt)

    s_analytic, h_m = stoker_shock_speed(h_l, h_r)
    analytic_pos = s_analytic * t_end

    results = {}
    for fr in (0.0, 1.0, 0.8):
        eta = run_1d(tables, eta0, n_steps, dt, froude_max=fr, n=0.0)
        h = eta[0]
        shock_idx = np.where(h > h_r + 0.005)[0]
        shock_x = (shock_idx[-1] + 0.5) * dx - (n_res * dx) if len(shock_idx) else 0.0
        results[fr] = {
            "shock_from_dam_m": shock_x,
            "analytic_m": analytic_pos,
            "error_m": shock_x - analytic_pos,
            "rel_error": (shock_x - analytic_pos) / analytic_pos,
            "h_m_analytic": h_m,
        }
    return results


def case_macdonald(nx: int = 50, dx: float = 10.0, slope: float = 0.001,
                   q_unit: float = 1.0, n: float = 0.03,
                   n_steps: int = 1500, dt: float = 0.5) -> dict:
    """Steady uniform subcritical flow, DRIVEN to the design discharge.

    The normal-depth head is held at both ends (Dirichlet); the interior relaxes to
    uniform flow carrying q_unit. Only then is the mid depth normal-depth evidence.
    """
    r = 4
    dem = np.zeros((4, nx * r))
    for i in range(nx * r):
        dem[:, i] = -slope * (i * (dx / r))
    tables = build_tables(dem, r, dx / r)
    zc = dem[0, ::r][:nx]
    h_normal = (q_unit * n / np.sqrt(slope)) ** (3.0 / 5.0)

    results = {}
    for fr in (0.0, 1.0, 0.8):
        eta = (zc + h_normal).reshape(1, -1).copy()
        qx = np.zeros((1, nx + 1))
        qy = np.zeros((2, nx))
        for _ in range(n_steps):
            eta, qx, qy = nit_step(eta, qx, qy, tables, dt, n=n,
                                   face_rule="slope", friction="compound", froude_max=fr)
            eta[0, 0] = zc[0] + h_normal
            eta[0, -1] = zc[-1] + h_normal
        mid = nx // 2
        h_mid = float(eta[0, mid] - zc[mid])
        q_mid = float(qx[0, mid])
        fr_mid = abs(q_mid) / h_mid / np.sqrt(G * h_mid)
        results[fr] = {
            "h_normal_analytic": h_normal,
            "h_mid": h_mid,
            "error": h_mid - h_normal,
            "q_mid": q_mid,
            "q_design": q_unit,
            "froude_mid": fr_mid,
        }
    return results


# ------------------------- regression guards (pytest) -------------------------

def test_cap_retards_ritter_front():
    """Dry-bed dam break: a stronger cap leaves the front further back,
    cap-off ahead of Fr=1 ahead of Fr=0.8."""
    r = case_ritter(nx=200, t_end=18.0)
    off, f1, f08 = r[0.0]["front_m"], r[1.0]["front_m"], r[0.8]["front_m"]
    assert off > f1 > f08
    assert off - f08 >= 2.5  # net retardation of at least one cell at dx=2.5 m


def test_cap_retards_stoker_toe_at_fr08():
    """Wet-bed dam break: Fr=1 does not move the shock toe; Fr=0.8 retards it.
    The toe is non-increasing with cap strength (off >= Fr=1 > Fr=0.8)."""
    r = case_stoker(nx=200, t_end=18.0)
    off, f1, f08 = r[0.0]["shock_from_dam_m"], r[1.0]["shock_from_dam_m"], r[0.8]["shock_from_dam_m"]
    assert off >= f1 > f08


def test_cap_idle_on_true_normal_flow():
    """Driven uniform flow: the channel carries the design discharge (q_mid ~ 1),
    the cap stays sub-critical (Fr ~ 0.34) so it never binds, and the steady depth is
    the normal depth, identical whether the cap is off or on."""
    m = case_macdonald()
    for fr, v in m.items():
        assert abs(v["q_mid"] - v["q_design"]) / v["q_design"] < 0.02  # really at design flow
        assert v["froude_mid"] < 0.9                                   # sub-critical: cap cannot bind
        assert abs(v["error"]) < 1e-3                                  # holds the normal depth
    h = [m[fr]["h_mid"] for fr in (0.0, 1.0, 0.8)]
    assert max(h) - min(h) < 1e-9  # cap is idle: off == Fr1 == Fr0.8


def main():
    print("=== Ritter dry-bed (relative; base scheme is dissipative) ===")
    for fr, v in case_ritter().items():
        print(f"  Fr_max={fr:3.1f}  front={v['front_m']:7.1f} m  analytic={v['analytic_m']:7.1f} m  "
              f"error={v['error_m']:+6.1f} m  ({v['rel_error']:+.1%})")

    print("\n=== Stoker wet-bed (exact shock; toe position) ===")
    for fr, v in case_stoker().items():
        print(f"  Fr_max={fr:3.1f}  toe={v['shock_from_dam_m']:7.1f} m  analytic={v['analytic_m']:7.1f} m  "
              f"error={v['error_m']:+6.1f} m  ({v['rel_error']:+.1%})")

    print("\n=== MacDonald normal depth (DRIVEN to design discharge) ===")
    for fr, v in case_macdonald().items():
        print(f"  Fr_max={fr:3.1f}  h_mid={v['h_mid']:.4f}  normal={v['h_normal_analytic']:.4f}  "
              f"q_mid={v['q_mid']:.4f} (design {v['q_design']:.2f})  Fr_mid={v['froude_mid']:.3f}")


if __name__ == "__main__":
    main()
