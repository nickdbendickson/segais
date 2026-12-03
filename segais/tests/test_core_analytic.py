"""segais.core against analytical solutions: Stoker and Ritter dam breaks, Manning normal
depth, and the section-9b applicability criteria of Cozzolino et al. (2019).

The measured errors are printed (pytest -s shows them) and the asserted bounds are loose.
"""
import numpy as np
import pytest

from segais.core import SOLVERS, simulate

from _core_util import const_series, deck

G = 9.81


def stoker(x, t, hL, hR, x0):
    """Wet-bed dam break (Stoker): rarefaction, middle state, shock."""
    cL = np.sqrt(G * hL)

    def f(hm):
        return 2.0 * (cL - np.sqrt(G * hm)) - (hm - hR) * np.sqrt(0.5 * G * (hm + hR) / (hm * hR))

    a, b = hR, hL
    for _ in range(200):
        m = 0.5 * (a + b)
        a, b = (m, b) if f(m) > 0 else (a, m)
    hm = 0.5 * (a + b)
    um = 2.0 * (cL - np.sqrt(G * hm))
    s = hm * um / (hm - hR)
    cm = np.sqrt(G * hm)
    xi = (x - x0) / t
    return np.where(xi < -cL, hL,
                    np.where(xi < um - cm, (2.0 * cL - xi) ** 2 / (9.0 * G),
                             np.where(xi < s, hm, hR)))


# Relative L1 error bounds per solver (measured values in the README: acc/coa ~0.15,
# coc ~0.016, coh ~0.078, hyb ~0.096 at dx = 2.5 m). Local inertia without advection
# moves the shock too slowly, so the bounds are loose and differ by solver.
STOKER_BOUND = {"acc": 0.25, "coa": 0.25, "coc": 0.05, "coh": 0.15, "hyb": 0.15}


@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_stoker_wet_bed_dam_break(solver):
    nx, L, T = 400, 1000.0, 60.0
    dx = L / nx
    xc = (np.arange(nx) + 0.5) * dx
    h0 = np.where(xc < 500.0, 1.0, 0.1)[None, :]
    d = deck(np.zeros((1, nx)), h0, n=0.0, dx=dx, sim_time=T, dt_max=10.0)
    r = simulate(d, solver, "numpy")
    he = stoker(xc, T, 1.0, 0.1, 500.0)
    err = np.abs(r.h[0] - he)
    rel = err.sum() / np.abs(he - 0.1).sum()
    print(f"\nStoker {solver}: L1 mean {err.mean():.4f} m, relative L1 {rel:.4f}")
    assert rel < STOKER_BOUND[solver]
    assert abs(r.stats["mass_error_m3"]) < 1e-9 * r.stats["initial_volume_m3"]


@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_ritter_dry_bed_front_is_reported(solver):
    """Ritter dry-bed dam break: the exact front runs at 2 sqrt(g h0). Local inertia is
    expected to lag; the error is reported. [C19]'s front criterion rejects the case."""
    nx, dx, T, h0v = 500, 2.0, 40.0, 1.0
    xc = (np.arange(nx) + 0.5) * dx
    h0 = np.where(xc < 300.0, h0v, 0.0)[None, :]
    d = deck(np.zeros((1, nx)), h0, n=0.0, dx=dx, sim_time=T, dt_max=10.0)
    r = simulate(d, solver, "numpy")
    wet = np.nonzero(r.h[0] > 1e-3)[0]
    x_front = (wet.max() + 1) * dx - 300.0
    x_exact = 2.0 * np.sqrt(G * h0v) * T
    err = (x_front - x_exact) / x_exact
    lia = r.stats["lia_check"]
    print(f"\nRitter {solver}: front {x_front:.1f} m vs exact {x_exact:.1f} m "
          f"({100 * err:+.1f}%), median front speed {lia['front_speed_mps']:.3f} m/s, "
          f"front shock {lia['front_shock_height_m']:.3f} m, verdict {lia['verdict']!r}")
    assert np.isfinite(err) and x_front > 0.0
    assert lia["front_cells"] > 0
    assert lia["front_speed_mps"] > lia["front_speed_limit_mps"]
    assert lia["front_ok"] is False
    assert lia["verdict"] != "ok"


@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_stoker_wet_bed_verdict_is_reported(solver):
    """[C19]'s criteria do not flag a wet-bed dam break on a flat bed: there is no wetting
    front and beta = 0 on every face. Reported, so the behaviour is pinned."""
    nx, dx = 400, 2.5
    xc = (np.arange(nx) + 0.5) * dx
    h0 = np.where(xc < 500.0, 1.0, 0.1)[None, :]
    lia = simulate(deck(np.zeros((1, nx)), h0, n=0.0, dx=dx, sim_time=60.0, dt_max=10.0),
                   solver, "numpy").stats["lia_check"]
    print(f"\nStoker {solver} lia_check: {lia}")
    assert lia["front_cells"] == 0 and lia["front_ok"] is True
    assert lia["rel_head_change"] == 0.0
    assert lia["verdict"] == "ok"


def test_slow_shallow_inflow_front_is_accepted():
    """A small inflow over a gentle slope advances slower than u_lim = 0.31 m/s."""
    nx, dx, S0 = 60, 5.0, 1e-3
    z = (-S0 * dx * np.arange(nx))[None, :]
    d = deck(z, None, n=0.05, dx=dx, sim_time=1200.0, dt_max=5.0,
             sources=[(0, 0, const_series(0.01))])
    lia = simulate(d, "acc", "numpy").stats["lia_check"]
    print(f"\nslow inflow: {lia}")
    assert lia["front_cells"] > 10
    assert lia["front_speed_mps"] < lia["front_speed_limit_mps"] == pytest.approx(0.3132, abs=1e-4)
    assert lia["front_shock_height_m"] < 0.02
    assert lia["front_ok"] is True
    assert lia["verdict"] == "ok"


def test_receding_cells_are_counted():
    """A puddle on a slope drains through a FREE edge: cells that held > H_CHECK and later
    fell below H_DRY are reported (local inertia cannot model receding fronts)."""
    nx, dx = 30, 2.0
    z = (0.1 - 0.05 * np.arange(nx))[None, :]
    h0 = np.where(np.arange(nx) < 5, 0.3, 0.0)[None, :]
    d = deck(z, h0, n=0.03, dx=dx, sim_time=600.0, dt_max=2.0, free=("E",))
    lia = simulate(d, "acc", "numpy").stats["lia_check"]
    assert lia["receding_cells"] > 0


def test_manning_normal_depth_on_sloping_plane():
    """theta = 1 ACC on a uniform slope with a steady inflow reaches Manning normal depth."""
    nx, dx, S0, n, q = 100, 20.0, 1e-3, 0.03, 0.5
    z = (-S0 * dx * np.arange(nx))[None, :]
    d = deck(z, None, n=n, dx=dx, sim_time=6 * 3600.0, dt_max=10.0, free=("E",),
             sources=[(0, 0, const_series(q))])
    r = simulate(d, "acc", "numpy", theta=1.0)
    hn = (q * n / np.sqrt(S0)) ** 0.6
    mid = r.h[0, 20:80]
    print(f"\nnormal depth {hn:.6f} m; middle reach {mid.min():.6f}..{mid.max():.6f} m")
    assert np.max(np.abs(mid - hn)) / hn < 0.01
    assert np.max(np.abs(r.qx[0, 20:80] - q)) / q < 0.01
    st = r.stats
    assert abs(st["mass_error_m3"]) / st["vol_in_m3"] < 1e-9


@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_bed_drop_flume_flags_drop_faces(solver):
    """A 0.3 m front running over a 0.5 m bed drop: z1 - z2 > 1.56 h1 ([C19] Sec. 7.2)."""
    nx, dx = 80, 1.0
    z = np.where(np.arange(nx) < 40, 0.5, 0.0)[None, :]
    h0 = np.where(np.arange(nx) < 10, 0.3, 0.0)[None, :]
    d = deck(z, h0, n=0.02, dx=dx, sim_time=60.0, dt_max=1.0, free=("E",),
             sources=[(0, 0, const_series(0.4))])
    r = simulate(d, solver, "numpy")
    lia = r.stats["lia_check"]
    print(f"\nbed drop {solver}: {lia}")
    assert r.h[0, 45:].max() > 0.01                    # the front went over the drop
    assert lia["drop_faces"] > 0


def test_lake_at_rest_diagnostics_are_quiet():
    rng = np.random.default_rng(2)
    z = rng.uniform(0.0, 0.9, (10, 10))
    h0 = 1.0 - z
    lia = simulate(deck(z, h0, dx=5.0, sim_time=100.0), "coh", "numpy").stats["lia_check"]
    assert lia["drop_faces"] == 0
    assert lia["rel_head_change"] == 0.0
    assert lia["receding_cells"] == 0
    assert lia["max_face_froude"] < 1e-9
    assert lia["front_speed_mps"] is None and lia["front_ok"] is True
    assert lia["verdict"] == "ok"
