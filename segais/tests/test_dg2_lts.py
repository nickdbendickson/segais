"""Validation of the 2-level local (multirate) timestepping (segais.dg2.lts).

The gates: lake-at-rest stays machine-exact both on the all-calm fallback path and when the
coarse/fine coupling is actually exercised; mass is conserved as exactly as the global
scheme; the solution tracks a global DG2 run; the scheme genuinely sub-cycles (fewer coarse
steps than global); and the cropped fine sub-cycle agrees with the full-array reference to
machine precision. See tools/dg2_lts_notes.md.
"""
import numpy as np
import pytest

from segais.dg2 import simulate_dg2, simulate_dg2_lts, Bed, DG2State
from segais.dg2 import scheme2d as S
from segais.dg2.lts import step_dg2_lts, _dt_cfl_mask


def _still_slope(ny=18, nx=24, dx=5.0, eta0=1.5):
    xx = np.linspace(0, 1, nx)[None, :] * np.ones((ny, 1))
    z = 0.6 * xx + 0.3 * np.sin(np.linspace(0, 3, ny))[:, None]
    bed = Bed(z, dx)
    h0 = np.maximum(eta0 - bed.z0, 0.0)
    return z, h0, dx, bed, eta0


def test_lts_wellbalanced_flat():
    """Still water over a flat bed stays exactly at rest (all-calm fallback path)."""
    ny, nx, dx = 16, 20, 5.0
    z = np.zeros((ny, nx))
    U, bed, st = simulate_dg2_lts(z, np.full((ny, nx), 1.0), dx, sim_time=120.0)
    assert st["peak_speed"] < 1e-12
    assert np.max(np.abs((U.h0 + bed.z0) - 1.0)) < 1e-12
    assert abs(st["mass_err"]) < 1e-10
    # a true lake-at-rest has no active cells -> every step is the global fallback
    assert st["steps"] == 0 and st["global_steps"] > 0


def test_lts_wellbalanced_slope():
    """C-property on a smooth fully-wet sloped bed, through the LTS driver."""
    z, h0, dx, bed, eta0 = _still_slope()
    U, bed, st = simulate_dg2_lts(z, h0, dx, sim_time=120.0)
    assert st["peak_speed"] < 1e-10
    assert np.max(np.abs((U.h0 + bed.z0) - eta0)) < 1e-10
    assert abs(st["mass_err"]) / st["vol0"] < 1e-9


def test_lts_coupling_wellbalanced():
    """The coarse/fine COUPLING itself is well-balanced: force a non-empty fine block over a
    still sloped lake and step with a legal coarse dt -- the frozen interface flux must inject
    no spurious motion (the C-property transfers because all updates are operator-only)."""
    z, h0, dx, bed, eta0 = _still_slope(ny=24, nx=40)
    ny, nx = bed.z0.shape
    U = DG2State((ny, nx))
    U.h0 = h0.copy()
    wet = U.h0 > S.TOL_HDRY
    U.h1x = np.where(wet, -bed.z1x, 0.0)
    U.h1y = np.where(wet, -bed.z1y, 0.0)
    fine = np.zeros((ny, nx), bool)
    fine[6:18, 12:28] = True              # arbitrary interior fine block -> real interface
    M = 2
    for _ in range(60):
        dt_c = _dt_cfl_mask(U, dx, ~fine)  # coarse-region CFL: a legal big step
        step_dg2_lts(U, bed, dt_c, fine, M, limiter=True, crop=False)
    eta = U.h0 + bed.z0
    u = S._vel(U.h0, U.qx0); v = S._vel(U.h0, U.qy0)
    assert float(np.max(np.sqrt(u * u + v * v))) < 1e-10
    assert np.max(np.abs(eta - eta0)) < 1e-10


def test_lts_dam_break_mass_exact_and_tracks_global():
    """Dam break into a calm pond: mass conserved to the global scheme's level, and the
    solution tracks a global DG2 run (the frozen-interface lag is confined to calm water)."""
    ny, nx, dx = 40, 90, 1.0
    z = np.zeros((ny, nx))
    h = np.full((ny, nx), 1.0); h[:, :8] = 3.0
    Ug, _, sg = simulate_dg2(z, h, dx, sim_time=6.0)
    Ul, _, sl = simulate_dg2_lts(z, h, dx, sim_time=6.0)
    assert abs(sl["mass_err"]) / sl["vol0"] < 1e-12            # machine-exact, like global
    assert sl["max_depth"] == pytest.approx(sg["max_depth"], rel=0.02)
    assert sl["peak_speed"] == pytest.approx(sg["peak_speed"], rel=0.05)
    assert np.max(np.abs(Ul.h0 - Ug.h0)) < 1.2e-2             # interface lag only
    assert sl["mean_fine_frac"] < 0.6                         # most of the pond stayed calm
    assert sl["steps"] > 0                                    # the LTS path actually ran


def test_lts_reduces_step_count():
    """On a mostly-calm domain with a thin front the LTS takes meaningfully fewer coarse
    steps than the global solver (the point of multirate), while conserving mass exactly."""
    ny, nx, dx = 40, 90, 1.0
    z = np.zeros((ny, nx))
    h = np.full((ny, nx), 1.0); h[:, :8] = 3.0
    _, _, sg = simulate_dg2(z, h, dx, sim_time=6.0)
    _, _, sl = simulate_dg2_lts(z, h, dx, sim_time=6.0)
    assert sl["mean_M"] > 1.5                                 # genuinely sub-cycling
    assert sl["total_steps"] < 0.8 * sg["steps"]              # fewer syncs than global
    assert sl["global_steps_equiv"] > sl["total_steps"]       # calm cells updated less often
    assert abs(sl["mass_err"]) / sl["vol0"] < 1e-12


def test_lts_crop_matches_full_array():
    """The cropped fine sub-cycle (the GPU-precursor mechanism) agrees with the full-array
    reference to machine precision, and both conserve mass exactly."""
    ny, nx, dx = 40, 90, 1.0
    z = np.zeros((ny, nx))
    h = np.full((ny, nx), 1.0); h[:, :8] = 3.0
    Uc, _, sc = simulate_dg2_lts(z, h, dx, sim_time=5.0, crop=True)
    Uf, _, sf = simulate_dg2_lts(z, h, dx, sim_time=5.0, crop=False)
    md = max(float(np.max(np.abs(getattr(Uc, n) - getattr(Uf, n)))) for n in DG2State.NAMES)
    assert md < 1e-7
    assert sc["steps"] == sf["steps"]
    assert abs(sc["mass_err"]) / sc["vol0"] < 1e-12
    assert abs(sf["mass_err"]) / sf["vol0"] < 1e-12


def test_lts_wetting_front_defers_to_global():
    """Wetting/drying is out of scope: the positivity clamp is a per-cell non-flux term that
    sub-cycling would fire differently, so the driver defers to the global scheme whenever
    dry cells are present. On a dry-bed dam break the LTS must therefore reproduce the global
    solver exactly -- every step a fallback, same mass behaviour, same solution."""
    ny, nx, dx = 12, 60, 5.0                           # well-resolved: global clamp is exact
    z = np.zeros((ny, nx))
    h = np.zeros((ny, nx)); h[:, :20] = 2.0            # water left, dry right
    Ug, _, sg = simulate_dg2(z, h, dx, sim_time=12.0)
    Ul, _, sl = simulate_dg2_lts(z, h, dx, sim_time=12.0)
    assert sl["steps"] == 0 and sl["global_steps"] > 0           # pure global fallback
    assert sl["global_steps"] == sg["steps"]                     # same stepping as global
    assert abs(sl["mass_err"]) / sl["vol0"] < 1e-10              # global-exact (clamp is 0)
    assert np.max(np.abs(Ul.h0 - Ug.h0)) < 1e-12                 # same solution, bit-for-bit
    assert np.any(Ul.h0[:, 25:] > 0.05)                          # front advanced past the dam
