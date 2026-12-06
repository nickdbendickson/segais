"""segais.core: the C++ build is bit-identical to NumPy, and thread count does not matter."""
import os

import numpy as np
import pytest

from segais.core import SOLVERS, simulate

from _core_util import bits, deck, have_cpu
from segais.deck import Series

pytestmark = pytest.mark.skipif(not have_cpu(), reason="no C++ compiler for the core CPU build")

FIELDS = ("h", "qx", "qy")
TRACK = ("hmax", "vmax", "inittm", "maxtm", "frmax", "relx", "rely", "dropx", "dropy", "tfront",
         "deep", "recede")
STATS = ("steps", "t_end_s", "min_dt_s", "vol_in_m3", "vol_out_m3", "initial_volume_m3",
         "final_volume_m3", "mass_error_m3", "max_depth_m", "max_velocity_mps", "lia_check")


def _mixed_deck(ny=30, nx=41, fric2d=True):
    """Bumpy bed, a dry island, no-data, two FREE edges, a varying inflow and a dam break."""
    rng = np.random.default_rng(11)
    z = rng.uniform(0.0, 0.4, (ny, nx)) + 0.01 * np.arange(nx)[None, ::-1]
    z[8:12, 20:24] = 3.0
    valid = np.ones((ny, nx), bool)
    valid[18:22, 5:9] = False
    z[~valid] = -9999.0
    h0 = np.where(np.arange(nx)[None, :] < 12, 1.2, 0.0) * np.ones((ny, 1))
    n = rng.uniform(0.02, 0.06, (ny, nx))
    src = Series(np.array([0.0, 20.0, 50.0, 80.0]), np.array([0.0, 3.0, 1.0, 1.5]))
    d = deck(z, h0, n=n, dx=4.0, sim_time=90.0, dt_max=3.0, free=("E", "S"),
             sources=[(3, 30, src)], valid=valid)
    d.fric2d = fric2d
    return d


def _assert_same(a, b):
    for f in FIELDS:
        assert np.array_equal(bits(getattr(a, f)), bits(getattr(b, f))), f
    for f in TRACK:
        x, y = getattr(a.track, f), getattr(b.track, f)
        if x.dtype == np.float64:
            assert np.array_equal(bits(x), bits(y)), f
        else:
            assert np.array_equal(x, y), f
    for k in STATS:
        assert a.stats[k] == b.stats[k], k


@pytest.mark.parametrize("fric2d", [True, False])
@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_cpu_bit_identical_to_numpy(solver, fric2d):
    d = _mixed_deck(fric2d=fric2d)
    a = simulate(d, solver, "numpy")
    b = simulate(d, solver, "cpu")
    assert a.stats["steps"] > 20 and a.stats["vol_out_m3"] > 0 and a.stats["vol_in_m3"] > 0
    _assert_same(a, b)


@pytest.mark.parametrize("solver", ["coa", "coc"])
def test_cpu_bit_identical_one_wide(solver):
    """Degenerate 1-cell-wide grids (FREE edges use the cell's own bed as the inner surface)."""
    for shape in ((1, 25), (25, 1)):
        z = np.linspace(0.5, 0.0, 25).reshape(shape)
        d = deck(z, np.full(shape, 0.3), dx=2.0, sim_time=40.0, free=("N", "S", "E", "W"))
        _assert_same(simulate(d, solver, "numpy"), simulate(d, solver, "cpu"))


@pytest.mark.parametrize("solver", ["acc", "coh", "coc"])
def test_thread_count_does_not_change_results(solver):
    d = _mixed_deck(ny=64, nx=57)
    runs = [simulate(d, solver, "cpu", threads=t) for t in (1, 2, 3, max(4, os.cpu_count() or 1))]
    assert runs[0].stats["threads"] == 1
    for r in runs[1:]:
        _assert_same(runs[0], r)


def test_thread_count_from_environment(monkeypatch):
    from segais.core.cpu import load_library
    if not load_library().core_has_openmp():
        pytest.skip("core CPU build has no OpenMP")
    # SEGAIS_THREADS and OMP_NUM_THREADS outrank DAMSAFETY_MF_THREADS / come before it, so a
    # setting in the caller's shell must not leak into this test
    for k in ("SEGAIS_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    d = _mixed_deck(ny=40, nx=33)
    monkeypatch.setenv("DAMSAFETY_MF_THREADS", "1")
    a = simulate(d, "coc", "cpu")
    monkeypatch.setenv("DAMSAFETY_MF_THREADS", "3")
    b = simulate(d, "coc", "cpu")
    assert (a.stats["threads"], b.stats["threads"]) == (1, 3)
    _assert_same(a, b)


def test_thread_count_priority(monkeypatch):
    """SEGAIS_THREADS wins, then OMP_NUM_THREADS (first entry), then the allowed cores."""
    from segais.kernel.cpu_backend import threads_wanted
    for k in ("SEGAIS_THREADS", "DAMSAFETY_MF_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    assert threads_wanted() == max(1, cores)
    # Small grids get fewer threads, one per 16,384 cells, when nothing is set.
    assert threads_wanted(cells=1200) == 1
    assert threads_wanted(cells=40000) == min(max(1, cores), 2)
    assert threads_wanted(cells=10**9) == max(1, cores)
    monkeypatch.setenv("OMP_NUM_THREADS", "3,2")
    assert threads_wanted() == 3
    assert threads_wanted(cells=1200) == 3        # an explicit setting is never capped
    monkeypatch.setenv("SEGAIS_THREADS", "2")
    assert threads_wanted() == 2
    monkeypatch.setenv("SEGAIS_THREADS", "junk")
    assert threads_wanted() == 3


def test_idle_threads_sleep_unless_asked(monkeypatch):
    from segais.kernel.cpu_backend import passive_openmp
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    monkeypatch.delenv("SEGAIS_OMP_SPIN", raising=False)
    passive_openmp()
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")       # the user's choice is kept
    passive_openmp()
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"
    monkeypatch.delenv("OMP_WAIT_POLICY")
    monkeypatch.setenv("SEGAIS_OMP_SPIN", "1")
    passive_openmp()
    assert "OMP_WAIT_POLICY" not in os.environ
