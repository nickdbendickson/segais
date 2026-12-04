"""The conveyance-table path through nit_step reproduces the direct "subedge" run.

build_conv_tables + nit_step(conv=...) looks up each face's wetted area and conveyance
from a per-face depth table at the face level z = max(eta_L, eta_R), instead of
re-summing the sub-edge depths every step. These tests pin that it (a) matches the
direct sub-edge run to the table's accuracy on a varied wet deck, (b) conserves the same
volume, and (c) refuses rules it does not model.
"""
from __future__ import annotations

import numpy as np
import pytest

from segais.kernel.nit_tables import build_tables
from segais.kernel.engine_nit_ref import nit_step, build_conv_tables


def _deck(seed=2, ny=16, nx=20, r=4):
    rng = np.random.default_rng(seed)
    dem = rng.uniform(0.0, 1.2, (ny * r, nx * r))
    tab = build_tables(dem, r, 2.5)
    eta0 = tab["zbed"] + rng.uniform(0.0, 0.5, (ny, nx))
    return tab, eta0


def _run(tab, eta0, conv=None, steps=40):
    ny, nx = eta0.shape
    e, qx, qy = eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    for _ in range(steps):
        e, qx, qy = nit_step(e, qx, qy, tab, 0.05, n=0.05, face_rule="subedge",
                             friction="compound", conv=conv)
    return e, qx, qy


def test_conv_table_matches_direct_subedge_run():
    tab, eta0 = _deck()
    conv = build_conv_tables(tab, n_levels=32, depth_pad=6.0, power=1.5)
    eD, qxD, qyD = _run(tab, eta0)
    eT, qxT, qyT = _run(tab, eta0, conv=conv)
    zbed = tab["zbed"]
    hD = np.maximum(eD - zbed, 0.0)
    hT = np.maximum(eT - zbed, 0.0)
    # bulk volume must match tightly; the residual is the convex-interp tail at the front
    assert abs(hD.sum() - hT.sum()) / hD.sum() < 1e-3
    assert np.max(np.abs(eD - eT)) < 0.02          # sub-2cm free-surface difference
    # wet-extent agreement (Jaccard) is near-perfect
    wetD, wetT = hD > 1e-3, hT > 1e-3
    jac = (wetD & wetT).sum() / max((wetD | wetT).sum(), 1)
    assert jac > 0.98


def test_conv_table_rejects_unsupported_rule():
    tab, eta0 = _deck()
    conv = build_conv_tables(tab, n_levels=16)
    ny, nx = eta0.shape
    qx = np.zeros((ny, nx + 1)); qy = np.zeros((ny + 1, nx))
    with pytest.raises(ValueError):
        nit_step(eta0, qx, qy, tab, 0.05, face_rule="slope", conv=conv)


def test_build_conv_tables_shapes():
    tab, _ = _deck()
    conv = build_conv_tables(tab, n_levels=24)
    fx = tab["faces_x"]; fy = tab["faces_y"]
    assert conv["x"]["levels"].shape == fx.shape[:2] + (24,)
    assert conv["y"]["S_h53"].shape == fy.shape[:2] + (24,)
