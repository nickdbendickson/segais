"""A nearly dry cell next to a deep one must not shrink the time step.

A step rule that divides a cell's discharge by its own depth (floored at 1e-4 m) gives a
fringe cell an apparent speed of 25-200 m/s and stalls the run at dt ~ 0.1 s. Here
both the core solvers and NIT take speeds from faces at least 1 cm deep, so the step
is set by the real flow."""
import numpy as np
import pytest

from segais.core import scheme
from segais.core.run import Track, make_grid
from _core_util import deck

G = 9.81


@pytest.mark.parametrize("solver", ["acc", "coh", "hyb"])
def test_core_step_ignores_a_dry_fringe_cell(solver):
    z = np.zeros((1, 3))
    d = deck(z, dx=30.0)
    grid = make_grid(d, solver)
    h = np.array([[1.0, 1e-4, 0.0]])
    qx = np.zeros((1, 4))
    qy = np.zeros((2, 3))
    qx[0, 2] = 0.028                    # a little water leaving the fringe cell
    qx[0, 1] = 0.028
    smax = scheme.observe(grid, h, qx, qy, 0.0, Track.new(h.shape, 0.0))
    assert smax == pytest.approx(np.sqrt(G * 1.0) + 0.028, rel=0.05)
    dt = 0.7 * 30.0 / smax
    assert dt > 5.0                     # was ~0.1 s with the cell-depth rule


def test_nit_step_ignores_a_dry_fringe_cell():
    from segais.kernel.nit_tables import build_tables
    from segais.kernel.engine_nit_ref import suggest_dt
    tables = build_tables(np.zeros((1, 3)), r=1, dx_fine=30.0)
    eta = np.array([[1.0, 1e-4, 0.0]])
    qx = np.zeros((1, 4))
    qy = np.zeros((2, 3))
    qx[0, 1] = qx[0, 2] = 0.028
    dt = suggest_dt(eta, qx, qy, tables, 0.7, 60.0, 0.0, ())
    assert dt == pytest.approx(0.7 * 30.0 / np.sqrt(G * 1.0), rel=0.05)
