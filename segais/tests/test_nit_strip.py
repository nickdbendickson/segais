"""The compiled kernel's "strip" face rules must match the numpy reference.

The strip rules (centre-to-centre conveyance, van Ormondt et al. 2025) take each face's
(mean depth, mean depth^(5/3)) from the smallest-conveyance of three pieces — the face line
and the two half-boxes between the cell centres — instead of the face line alone. The C++
kernel (cpu_kernels_nit.strip_hk) and the numpy reference (nit_connectivity.strip_hk) must
agree, or a broken kernel strip would pass silently. These pin the two together on a varied
wet bed over 30 steps, and pin that strip is actually distinct from the subedge rule it
falls back from, and that it needs the fine DEM blocks.
"""
from __future__ import annotations

import numpy as np
import pytest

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


@pytest.mark.parametrize("rule", ["strip", "strip_lin"])
@pytest.mark.parametrize("friction", ["compound", "mean"])
def test_strip_cpu_matches_reference(rule, friction):
    """Compiled strip vs numpy strip: both strip rules, both frictions, 30 steps."""
    tables, eta0 = _deck()
    e1, qx1, qy1 = _zeros(eta0)
    e2, qx2, qy2 = _zeros(eta0)
    for _ in range(30):
        e1, qx1, qy1 = nit_step(e1, qx1, qy1, tables, 0.05, n=0.05,
                                face_rule=rule, friction=friction)
        e2, qx2, qy2 = nit_step_cpu(e2, qx2, qy2, tables, 0.05, n=0.05,
                                    face_rule=rule, friction=friction)
    assert np.max(np.abs(e1 - e2)) < 1e-12
    assert np.max(np.abs(qx1 - qx2)) < 1e-12
    assert np.max(np.abs(qy1 - qy2)) < 1e-12


def test_strip_differs_from_subedge():
    """The strip rules must actually change the result, else the branch is dead code."""
    tables, eta0 = _deck(seed=9)
    base = _zeros(eta0)
    strip = _zeros(eta0)
    b = base
    s = strip
    for _ in range(20):
        b = nit_step(*b, tables=tables, dt=0.05, n=0.05, face_rule="subedge")
        s = nit_step(*s, tables=tables, dt=0.05, n=0.05, face_rule="strip")
    assert np.max(np.abs(b[0] - s[0])) > 1e-4


def test_strip_needs_fine_blocks():
    """Strip needs the fine DEM blocks; without them it must raise, not silently fall back."""
    tables, eta0 = _deck(seed=11)
    tables = dict(tables)
    tables.pop("dem_blocks", None)
    e, qx, qy = _zeros(eta0)
    with pytest.raises(ValueError, match="strip"):
        nit_step(e, qx, qy, tables, 0.05, n=0.05, face_rule="strip")
