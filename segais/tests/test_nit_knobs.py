"""Unit tests for the NIT Froude cap knob.

Against the public nit_step(..., froude_max=) reference API and the compiled
nit_step_cpu, face_rule="slope", friction="compound". The depth-dependent n
knob was dropped (it lowered CSI on every grid tested), so only the cap is here.
"""
from __future__ import annotations

import numpy as np
from segais.kernel.engine_nit_ref import nit_step
from segais.kernel.nit_backend import nit_step_cpu
from segais.kernel.nit_tables import build_tables

G = 9.81


def _flat(nx=20, ny=10, dx=10.0, r=4, z=0.0):
    dem = np.full((ny * r, nx * r), z)
    return build_tables(dem, r, dx / r), dx


def test_lake_at_rest_holds_with_cap():
    tables, dx = _flat()
    ny, nx = 10, 20
    eta = np.full((ny, nx), 1.0)
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    for _ in range(20):
        eta, qx, qy = nit_step(eta, qx, qy, tables, 0.1,
                               face_rule="slope", friction="compound",
                               froude_max=1.0)
    assert np.allclose(eta, 1.0, atol=1e-10)
    assert np.allclose(qx, 0.0, atol=1e-10)
    assert np.allclose(qy, 0.0, atol=1e-10)


def test_mass_closed():
    tables, dx = _flat(nx=30, ny=15)
    ny, nx = 15, 30
    eta = np.zeros((ny, nx))
    eta[:, :10] = 0.5
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    v0 = eta.sum() * (dx * dx)  # closed boundary, flat bed
    for _ in range(50):
        eta, qx, qy = nit_step(eta, qx, qy, tables, 0.05,
                               face_rule="slope", friction="compound",
                               froude_max=1.0)
    v1 = eta.sum() * (dx * dx)
    assert abs(v1 - v0) / v0 < 1e-8


def test_cap_binds_to_rectangular_limit():
    """A supercritical start is pulled to the Fr=1 rectangular limit, not to zero.

    Flat bed, eta=2 m, so the face mean depth and wet hydraulic depth are both 2 m
    and the limit is 1.0 * h * sqrt(g*h) = 2*sqrt(2g) = 8.859 m^2/s. The uncapped
    step leaves ~19.8; a correct cap lands on 8.859, stays positive, and sits below
    the uncapped value. (A cap that zeroed q would also beat the old `< 10` check.)
    """
    tables, dx = _flat(nx=5, ny=1)
    eta = np.full((1, 5), 2.0)
    qx = np.zeros((1, 6))
    qx[0, 1] = 20.0  # already supercritical on that face
    qy = np.zeros((2, 5))
    _, qx_cap, _ = nit_step(eta.copy(), qx.copy(), qy.copy(), tables, 0.1,
                            face_rule="slope", friction="compound", froude_max=1.0)
    _, qx_off, _ = nit_step(eta.copy(), qx.copy(), qy.copy(), tables, 0.1,
                            face_rule="slope", friction="compound", froude_max=0.0)
    limit = 1.0 * 2.0 * np.sqrt(G * 2.0)  # 8.859
    q = qx_cap[0, 1]
    assert q > 0.0                         # not zeroed, not reversed
    assert abs(q - limit) < 1e-2           # sits on the rectangular Fr=1 limit
    assert q < abs(qx_off[0, 1])           # and below the uncapped step (~19.8)


def test_cap_cpu_matches_reference():
    """The compiled cap must agree with the Python reference, else a broken C++
    cap would pass silently. Varied wet bed, cap on, 30 steps."""
    rng = np.random.default_rng(3)
    ny, nx, r = 16, 20, 4
    dem = rng.uniform(0.0, 1.2, (ny * r, nx * r))
    tables = build_tables(dem, r, 2.5)
    eta0 = tables["zbed"] + rng.uniform(0.0, 0.5, (ny, nx))
    e1, qx1, qy1 = eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    e2, qx2, qy2 = eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    for _ in range(30):
        e1, qx1, qy1 = nit_step(e1, qx1, qy1, tables, 0.05, n=0.05,
                                face_rule="slope", friction="compound", froude_max=1.0)
        e2, qx2, qy2 = nit_step_cpu(e2, qx2, qy2, tables, 0.05, n=0.05,
                                    face_rule="slope", friction="compound", froude_max=1.0)
    assert np.max(np.abs(e1 - e2)) == 0.0
    assert np.max(np.abs(qx1 - qx2)) < 1e-12
    assert np.max(np.abs(qy1 - qy2)) < 1e-12


if __name__ == "__main__":
    test_lake_at_rest_holds_with_cap()
    test_mass_closed()
    test_cap_binds_to_rectangular_limit()
    test_cap_cpu_matches_reference()
    print("knob tests passed")
