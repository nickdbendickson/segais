"""The compiled kernel's convective (advection) term must match the numpy reference.

nit_step_cpu(..., advection=True) ports engine_nit_ref._adv_term into cpu_kernels_nit.cpp.
A broken C++ advection term would otherwise pass silently, so these pin it against the
numpy path (varied wet bed, 30 steps) and pin that advection OFF stays bit-identical to the
plain kernel on both backends.
"""
from __future__ import annotations

import numpy as np

from segais.kernel.engine_nit_ref import nit_step
from segais.kernel.nit_backend import nit_step_cpu
from segais.kernel.nit_tables import build_tables


def _deck(seed=3, ny=16, nx=20, r=4):
    rng = np.random.default_rng(seed)
    dem = rng.uniform(0.0, 1.2, (ny * r, nx * r))
    tables = build_tables(dem, r, 2.5)
    eta0 = tables["zbed"] + rng.uniform(0.0, 0.5, (ny, nx))
    return tables, eta0


def _zeros(eta0):
    ny, nx = eta0.shape
    return eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))


def test_advection_cpu_matches_reference():
    """Compiled advection vs numpy advection: slope rule, compound friction, 30 steps."""
    tables, eta0 = _deck()
    e1, qx1, qy1 = _zeros(eta0)
    e2, qx2, qy2 = _zeros(eta0)
    for _ in range(30):
        e1, qx1, qy1 = nit_step(e1, qx1, qy1, tables, 0.05, n=0.05,
                                face_rule="slope", friction="compound", advection=True)
        e2, qx2, qy2 = nit_step_cpu(e2, qx2, qy2, tables, 0.05, n=0.05,
                                    face_rule="slope", friction="compound", advection=True)
    assert np.max(np.abs(e1 - e2)) < 1e-12
    assert np.max(np.abs(qx1 - qx2)) < 1e-12
    assert np.max(np.abs(qy1 - qy2)) < 1e-12


def test_advection_cpu_matches_reference_subedge():
    """Also match on the subedge rule (the conveyance rule), where the face level differs."""
    tables, eta0 = _deck(seed=5)
    e1, qx1, qy1 = _zeros(eta0)
    e2, qx2, qy2 = _zeros(eta0)
    for _ in range(30):
        e1, qx1, qy1 = nit_step(e1, qx1, qy1, tables, 0.05, n=0.05,
                                face_rule="subedge", friction="compound", advection=True)
        e2, qx2, qy2 = nit_step_cpu(e2, qx2, qy2, tables, 0.05, n=0.05,
                                    face_rule="subedge", friction="compound", advection=True)
    assert np.max(np.abs(e1 - e2)) < 1e-12
    assert np.max(np.abs(qx1 - qx2)) < 1e-12
    assert np.max(np.abs(qy1 - qy2)) < 1e-12


def test_advection_off_bit_identical_both_backends():
    """advection=False must equal the plain kernel exactly on each backend (no silent drift)."""
    tables, eta0 = _deck(seed=7)
    # numpy: default vs explicit off
    a = _zeros(eta0); b = _zeros(eta0)
    # cpu: default vs explicit off
    c = _zeros(eta0); d = _zeros(eta0)
    for _ in range(25):
        a = nit_step(*a, tables=tables, dt=0.05, n=0.05, face_rule="slope", friction="compound")
        b = nit_step(*b, tables=tables, dt=0.05, n=0.05, face_rule="slope",
                     friction="compound", advection=False)
        c = nit_step_cpu(*c, tables=tables, dt=0.05, n=0.05, face_rule="slope", friction="compound")
        d = nit_step_cpu(*d, tables=tables, dt=0.05, n=0.05, face_rule="slope",
                         friction="compound", advection=False)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    for x, y in zip(c, d):
        assert np.array_equal(x, y)
    # and the two backends agree with each other with advection off
    for x, y in zip(a, c):
        assert np.max(np.abs(np.asarray(x) - np.asarray(y))) < 1e-12
