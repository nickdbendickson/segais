"""Validation of the slope-decoupled 2D RKDG2 core (segais.dg2).

These are the from-the-papers gates: exact well-balancing (C-property) on flat and
sloped wet beds, a mass-exact advancing wetting front on dry ground, and a stable,
physical, near-conservative wet bore. See tools/rkdg2_spec.md.
"""
import numpy as np
import pytest

from segais.dg2 import simulate_dg2, Bed


def test_wellbalanced_flat():
    """Still water over a flat bed stays exactly at rest (no motion, no drift)."""
    ny, nx, dx = 16, 20, 5.0
    z = np.zeros((ny, nx))
    U, bed, st = simulate_dg2(z, np.full((ny, nx), 1.0), dx, sim_time=120.0)
    assert st["peak_speed"] < 1e-12
    eta = U.h0 + bed.z0
    assert np.max(np.abs(eta - 1.0)) < 1e-12
    assert abs(st["mass_err"]) < 1e-10


def test_wellbalanced_slope():
    """C-property on a smooth fully-wet sloped/undulating bed: the slope modes must be
    balanced too (the decoupled bed-slope source, K18 Eqs. 85-86), not only the means."""
    ny, nx, dx = 18, 24, 5.0
    xx = np.linspace(0, 1, nx)[None, :] * np.ones((ny, 1))
    z = 0.6 * xx + 0.3 * np.sin(np.linspace(0, 3, ny))[:, None]
    eta0 = 1.5
    bed = Bed(z, dx)
    U, bed, st = simulate_dg2(z, np.maximum(eta0 - bed.z0, 0.0), dx, sim_time=120.0)
    assert st["peak_speed"] < 1e-10          # still 5 orders below any physical motion
    eta = U.h0 + bed.z0
    assert np.max(np.abs(eta - eta0)) < 1e-10
    assert abs(st["mass_err"]) / st["vol0"] < 1e-9


def test_bed_node_continuous():
    """The planar bed must share one value at each face node from both sides (both axes),
    which is what the well-balanced proof needs."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 1.2, (12, 15))
    bed = Bed(z, 5.0)
    zEn = bed.z0 + bed.z1x; zWn = bed.z0 - bed.z1x
    zSn = bed.z0 + bed.z1y; zNn = bed.z0 - bed.z1y
    assert np.max(np.abs(zEn[:, :-1] - zWn[:, 1:])) < 1e-13
    assert np.max(np.abs(zSn[:-1, :] - zNn[1:, :])) < 1e-13


def test_dam_break_dry_bed():
    """Wetting front advancing onto dry ground: mass exactly conserved, depth stays
    non-negative, result finite."""
    ny, nx, dx = 12, 60, 5.0
    z = np.zeros((ny, nx))
    h0 = np.zeros((ny, nx)); h0[:, :20] = 2.0
    U, bed, st = simulate_dg2(z, h0, dx, sim_time=12.0)
    assert np.all(U.h0 >= 0.0)
    assert np.isfinite(st["max_depth"]) and st["max_depth"] > 1.0
    assert abs(st["mass_err"]) / st["vol0"] < 1e-10
    assert np.any(U.h0[:, 25:] > 0.05)       # front has advanced past the dam


def test_dam_break_wet_bed():
    """Bore into a shallow wet layer (pre wall-reflection): stable, physical, and nearly
    mass-conserving (small error from the positivity clamp on the shock)."""
    ny, nx, dx = 12, 60, 5.0
    z = np.zeros((ny, nx))
    h0 = np.zeros((ny, nx)); h0[:, :20] = 2.0; h0[:, 20:] = 0.2
    U, bed, st = simulate_dg2(z, h0, dx, sim_time=12.0)
    assert np.all(U.h0 >= 0.0)
    assert np.isfinite(st["max_depth"]) and st["max_depth"] < 2.2    # no unphysical pile-up
    # the depth-slope wet/dry mode re-definition removes the negative overshoot, so the
    # bore is now essentially mass-exact (not just < 1e-3)
    assert abs(st["mass_err"]) / st["vol0"] < 1e-6


def test_fv1_mode_runs():
    """FV1 mode (slope modes held at zero) runs and conserves mass on a dry dam break."""
    ny, nx, dx = 10, 40, 5.0
    z = np.zeros((ny, nx))
    h0 = np.zeros((ny, nx)); h0[:, :15] = 1.5
    U, bed, st = simulate_dg2(z, h0, dx, sim_time=8.0, fv1=True)
    assert np.all(U.h0 >= 0.0)
    assert abs(st["mass_err"]) / st["vol0"] < 1e-10
    # FV1 => slope modes stay exactly zero
    assert np.max(np.abs(U.h1x)) == 0.0 and np.max(np.abs(U.qx1x)) == 0.0


def test_emergent_terrain_bounded_and_resolved_balanced():
    """Wet/dry mode re-definition keeps still water over emergent terrain stable (no
    blow-up), and *resolved* emergent terrain (a gentle ramp breaking the surface) is
    nearly balanced. A sharp sub-grid emergent wall is only bounded, not exactly balanced
    -- a documented planar-DG2 limitation."""
    ny, nx, dx = 16, 30, 5.0
    # (a) sharp block island, deep still water: must stay finite and bounded
    z = np.zeros((ny, nx)); z[6:10, 12:18] = 2.0
    bed = Bed(z, dx); eta0 = 1.0
    U, bed, st = simulate_dg2(z, np.maximum(eta0 - bed.z0, 0.0), dx, sim_time=120.0)
    assert np.isfinite(st["peak_speed"]) and st["peak_speed"] < 5.0
    assert np.all(U.h0 >= 0.0)
    # (b) a resolved ramp emerging through the surface: nearly at rest
    xx = np.linspace(0, 2.0, nx)[None, :] * np.ones((ny, 1)); z2 = xx
    bed2 = Bed(z2, dx)
    U2, bed2, st2 = simulate_dg2(z2, np.maximum(eta0 - bed2.z0, 0.0), dx, sim_time=120.0)
    eta2 = U2.h0 + bed2.z0; wet2 = U2.h0 > 1e-2
    assert np.max(np.abs(eta2[wet2] - eta0)) < 0.05


def test_dg2_sharper_than_fv1():
    """On a smooth sloshing hump the full DG2 keeps a sharper peak than FV1 (its reason
    for existing): compare peak depth retained after a short run."""
    ny, nx, dx = 8, 50, 2.0
    z = np.zeros((ny, nx))
    xc = np.arange(nx) * dx
    h0 = 1.0 + 0.3 * np.exp(-((xc - 50.0) ** 2) / (2 * 8.0 ** 2))[None, :] * np.ones((ny, 1))
    Ud, _, _ = simulate_dg2(z, h0.copy(), dx, sim_time=6.0)
    Uf, _, _ = simulate_dg2(z, h0.copy(), dx, sim_time=6.0, fv1=True)
    assert Ud.h0.max() >= Uf.h0.max() - 1e-9


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
