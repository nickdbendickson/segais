"""Unit tests for the Froude cap and shallow-flow n knobs.

Against the public nit_step(..., froude_max=, h_shallow=) API.
Draft for Claude to land with the knobs.
"""
from __future__ import annotations

import numpy as np
from segais.kernel.engine_nit_ref import nit_step
from segais.kernel.nit_tables import build_tables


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
                               froude_max=1.0, h_shallow=0.05)
    assert np.allclose(eta, 1.0, atol=1e-10)
    assert np.allclose(qx, 0.0, atol=1e-10)


def test_mass_closed():
    tables, dx = _flat(nx=30, ny=15)
    ny, nx = 15, 30
    eta = np.zeros((ny, nx))
    eta[:, :10] = 0.5
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    # volume from surface (flat bed)
    v0 = eta.sum() * (dx * dx)
    for _ in range(50):
        eta, qx, qy = nit_step(eta, qx, qy, tables, 0.05,
                               face_rule="slope", friction="compound",
                               froude_max=1.0)
    v1 = eta.sum() * (dx * dx)
    assert abs(v1 - v0) / v0 < 1e-8


def test_cap_binds():
    """Starting from a supercritical discharge, the cap should pull it back to Fr = froude_max."""
    tables, dx = _flat(nx=5, ny=1)
    eta = np.full((1, 5), 2.0)
    qx = np.zeros((1, 6))
    qx[0, 1] = 20.0          # already supercritical on that face
    qy = np.zeros((2, 5))
    _, qx2, _ = nit_step(eta, qx, qy, tables, 0.1,
                         face_rule="slope", friction="compound",
                         froude_max=1.0)
    _, qx3, _ = nit_step(eta, qx, qy, tables, 0.1,
                         face_rule="slope", friction="compound",
                         froude_max=0.0)
    assert abs(qx2[0, 1]) < abs(qx3[0, 1])
    assert abs(qx2[0, 1]) < 10.0   # below the Fr=1 rectangular cap ~8.9


if __name__ == "__main__":
    test_lake_at_rest_holds_with_cap()
    test_mass_closed()
    test_cap_binds()
    print("knob tests passed")
