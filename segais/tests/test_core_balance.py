"""segais.core: rest states, mass balance, FREE edges, inflow, no-data (spec section 8)."""
import numpy as np
import pytest

from segais.core import SOLVERS, simulate

from _core_util import BACKENDS, const_series, deck


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", sorted(SOLVERS))
@pytest.mark.parametrize("bed", ["flat", "bumpy"])
def test_lake_at_rest(solver, bed, backend):
    rng = np.random.default_rng(3)
    ny, nx = 12, 15
    if bed == "flat":
        z = np.zeros((ny, nx))
        z[4:6, 5:8] = 2.0                       # dry island above the lake
    else:
        z = rng.uniform(0.0, 0.9, (ny, nx))
        z[2:4, 9:12] = rng.uniform(1.1, 1.6, (2, 3))   # dry bumps above the lake
    eta0 = 1.0
    h0 = np.where(z < eta0, eta0 - z, 0.0)
    r = simulate(deck(z, h0, dx=5.0, sim_time=300.0), solver, backend)
    assert r.stats["steps"] > 50
    assert np.max(np.abs(r.h - h0)) < 1e-12
    assert np.max(np.abs(r.qx)) < 1e-12 and np.max(np.abs(r.qy)) < 1e-12
    assert r.track.vmax.max() < 1e-10


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_closed_dam_break_conserves_mass(solver, backend):
    rng = np.random.default_rng(5)
    ny, nx = 20, 30
    z = rng.uniform(0.0, 0.3, (ny, nx))
    h0 = np.zeros((ny, nx))
    h0[:, :10] = 2.0
    r = simulate(deck(z, h0, dx=5.0, sim_time=120.0), solver, backend)
    st = r.stats
    assert st["vol_in_m3"] == 0.0 and st["vol_out_m3"] == 0.0
    v0 = st["initial_volume_m3"]
    assert abs(st["mass_error_m3"]) / v0 < 1e-9
    assert abs(st["final_volume_m3"] - v0) / v0 < 1e-9
    assert r.h[:, -1].max() > 0.05             # the wave did travel
    assert np.all(r.h >= 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_free_edge_drains_and_balances(solver, backend):
    ny, nx = 6, 20
    z = np.tile(-0.002 * 10.0 * np.arange(nx), (ny, 1))     # gentle slope to the east
    h0 = np.full((ny, nx), 0.5)
    r = simulate(deck(z, h0, sim_time=600.0, free=("E",)), solver, backend)
    st = r.stats
    v0 = st["initial_volume_m3"]
    assert st["vol_out_m3"] > 0.2 * v0
    assert st["final_volume_m3"] < v0 - 0.2 * v0
    assert abs(st["mass_error_m3"]) / v0 < 1e-9
    # only the FREE side lets water out
    assert np.all(r.qx[:, 0] == 0) and np.all(r.qy[0, :] == 0) and np.all(r.qy[-1, :] == 0)
    assert np.all(r.qx[:, -1] >= 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("side", ["N", "S", "E", "W"])
def test_free_edge_each_side_is_outflow_only(side, backend):
    ny, nx = 8, 9
    jj, ii = np.mgrid[0:ny, 0:nx].astype(float)
    # bed falls towards `side`, so water leaves through it
    dist = {"N": jj, "S": ny - 1 - jj, "E": nx - 1 - ii, "W": ii}[side]
    z = 0.02 * dist
    h0 = np.full(z.shape, 0.4)
    r = simulate(deck(z, h0, sim_time=300.0, free=(side,)), "acc", backend)
    st = r.stats
    assert st["vol_out_m3"] > 0.0
    assert abs(st["mass_error_m3"]) / st["initial_volume_m3"] < 1e-9
    edge = {"N": -r.qy[0, :], "S": r.qy[-1, :], "E": r.qx[:, -1], "W": -r.qx[:, 0]}[side]
    assert np.all(edge >= 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_free_edge_keeps_a_flat_lake_at_rest(backend):
    """The FREE ghost surface (section 6) equals the cell's own surface on a flat lake,
    so a lake at rest does not start draining through a FREE edge."""
    z = np.zeros((6, 7))
    h0 = np.full(z.shape, 0.4)
    r = simulate(deck(z, h0, sim_time=200.0, free=("N", "S", "E", "W")), "acc", backend)
    assert r.stats["vol_out_m3"] == 0.0
    assert np.all(r.h == h0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_inflow_balances(solver, backend):
    z = np.zeros((10, 12))
    q = 0.8
    d = deck(z, None, dx=10.0, sim_time=400.0, sources=[(5, 6, const_series(q))])
    r = simulate(d, solver, backend)
    st = r.stats
    assert st["vol_in_m3"] == pytest.approx(q * 10.0 * 400.0, rel=1e-12)
    assert abs(st["mass_error_m3"]) / st["vol_in_m3"] < 1e-9
    assert st["final_volume_m3"] == pytest.approx(st["vol_in_m3"], rel=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_inflow_cannot_overdraw(backend):
    z = np.zeros((5, 5))
    h0 = np.full(z.shape, 0.01)
    d = deck(z, h0, dx=10.0, sim_time=200.0, sources=[(2, 2, const_series(-5.0))])
    r = simulate(d, "acc", backend)
    st = r.stats
    assert np.all(r.h >= 0.0)
    assert -st["vol_in_m3"] <= st["initial_volume_m3"] + 1e-9
    assert abs(st["mass_error_m3"]) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_nodata_cells_stay_dry(solver, backend):
    ny, nx = 16, 20
    z = np.zeros((ny, nx))
    valid = np.ones((ny, nx), bool)
    valid[3:13, 8:10] = False                  # a no-data wall with gaps top and bottom
    valid[0, 15] = False
    z[~valid] = -9999.0
    h0 = np.where(np.arange(nx)[None, :] < 8, 1.5, 0.0) * np.ones((ny, 1))
    h0[~valid] = 3.0                            # must be ignored
    d = deck(z, h0, dx=5.0, sim_time=200.0, valid=valid, free=("E",),
             sources=[(1, 1, const_series(0.3))])
    r = simulate(d, solver, backend)
    assert np.all(r.h[~valid] == 0.0)
    assert np.all(r.track.hmax[~valid] == 0.0)
    # faces touching a no-data cell carry nothing
    bad_x = ~valid[:, :-1] | ~valid[:, 1:]
    bad_y = ~valid[:-1, :] | ~valid[1:, :]
    assert np.all(r.qx[:, 1:-1][bad_x] == 0.0)
    assert np.all(r.qy[1:-1, :][bad_y] == 0.0)
    assert r.h[:, 12:].max() > 0.01            # water went round the wall
    st = r.stats
    assert abs(st["mass_error_m3"]) / (st["initial_volume_m3"] + st["vol_in_m3"]) < 1e-9
