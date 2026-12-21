"""The two DG2-based hybrids: FV1/DG2 order switch and ACC/DG2 model switch.

Checks the properties that must hold, not tuned magic numbers: both hybrids keep the
C-property exactly, conserve mass, drop to cheap mode on calm water, and the FV1/DG2
switch converges to full DG2 / full FV1 at the two threshold limits.
"""
import numpy as np

from segais.dg2 import simulate_dg2, Bed
from segais.dg2.hybrid import simulate_fv1dg2, simulate_accdg2


def _sloped_lake(ny=14, nx=20, dx=5.0, eta0=1.5):
    xx = np.linspace(0, 1, nx)[None, :] * np.ones((ny, 1))
    z = 0.6 * xx
    bed = Bed(z, dx)
    return z, np.maximum(eta0 - bed.z0, 0.0), dx, eta0


def _dam(ny=12, nx=60, dx=5.0, hdown=0.2):
    z = np.zeros((ny, nx))
    h0 = np.zeros((ny, nx)); h0[:, :20] = 2.0; h0[:, 20:] = hdown
    return z, h0, dx


def test_fv1dg2_wellbalanced():
    z, h0, dx, eta0 = _sloped_lake()
    U, bed, st = simulate_fv1dg2(z, h0, dx, 100.0)
    eta = U.h0 + bed.z0; wet = U.h0 > 1e-3
    assert st["peak_speed"] < 1e-10
    assert np.max(np.abs(eta[wet] - eta0)) < 1e-10
    assert st["mean_active_frac"] < 1e-9        # still water needs no DG2


def test_accdg2_wellbalanced():
    z, h0, dx, eta0 = _sloped_lake()
    U, bed, st = simulate_accdg2(z, h0, dx, 100.0)
    eta = U.h0 + bed.z0; wet = U.h0 > 1e-3
    assert st["peak_speed"] < 1e-10
    assert np.max(np.abs(eta[wet] - eta0)) < 1e-10
    assert st["mean_active_frac"] < 1e-9


def test_fv1dg2_converges_to_dg2_and_fv1():
    """Small threshold => DG2 wherever the field varies, so the solution tracks full DG2
    (uniform cells correctly stay FV1, where FV1==DG2 anyway). Huge threshold => only
    fronts are DG2 and the solution tracks full FV1. Active share is monotone in effort."""
    z, h0, dx = _dam()
    Ud, _, _ = simulate_dg2(z, h0.copy(), dx, 8.0)
    Uf, _, _ = simulate_dg2(z, h0.copy(), dx, 8.0, fv1=True)
    Uhi, _, shi = simulate_fv1dg2(z, h0.copy(), dx, 8.0, activity_thr=1e-9)
    Ulo, _, slo = simulate_fv1dg2(z, h0.copy(), dx, 8.0, activity_thr=1e6)
    assert shi["mean_active_frac"] > slo["mean_active_frac"]      # smaller thr => more DG2
    assert slo["mean_active_frac"] < 0.2                          # huge thr => fronts only
    # small-thr hybrid is closer to DG2 than to FV1; huge-thr hybrid is closer to FV1
    assert np.mean(np.abs(Uhi.h0 - Ud.h0)) < np.mean(np.abs(Uhi.h0 - Uf.h0))
    assert np.mean(np.abs(Ulo.h0 - Uf.h0)) < np.mean(np.abs(Ulo.h0 - Ud.h0))


def test_hybrids_conserve_mass_dry_front():
    z, h0, dx = _dam(hdown=0.0)
    for sim in (simulate_fv1dg2, simulate_accdg2):
        U, bed, st = sim(z, h0.copy(), dx, 10.0)
        assert np.all(U.h0 >= 0.0)
        assert abs(st["mass_err"]) / st["vol0"] < 1e-3
        assert np.isfinite(st["max_depth"])


def test_accdg2_cheap_on_subcritical_pond():
    """A gentle subcritical disturbance stays below the Froude switch, so ACC/DG2 runs
    the whole domain in the cheap (ACC/FV1) mode and still conserves mass."""
    ny, nx, dx = 18, 36, 5.0
    z = np.zeros((ny, nx)); h0 = np.full((ny, nx), 1.0); h0[8:11, 8:11] = 1.1
    U, bed, st = simulate_accdg2(z, h0, dx, 30.0)
    assert st["mean_active_frac"] < 0.05
    assert abs(st["mass_err"]) / st["vol0"] < 1e-9


def test_fv1dg2_front_is_localised():
    """On a mostly-calm pond with one small bump, the DG2-active share is well under
    100%: the hybrid spends second-order effort locally, not everywhere."""
    ny, nx, dx = 20, 40, 5.0
    z = np.zeros((ny, nx)); h0 = np.full((ny, nx), 1.0); h0[9:11, 9:11] = 1.1
    U, bed, st = simulate_fv1dg2(z, h0, dx, 20.0, activity_thr=1e-2)
    assert st["mean_active_frac"] < 0.9
    assert abs(st["mass_err"]) / st["vol0"] < 1e-9


def test_cli_dg2_solvers_run_and_spread(tmp_path):
    """`segais run --solver {dg2,fv1dg2,accdg2}` goes end-to-end on the example deck: it
    moves water, conserves mass, and writes a depth raster that spread past the dam."""
    import json
    import shutil
    from pathlib import Path

    from segais.cli import main

    here = Path(__file__).parent.parent / "examples"
    for solver in ("dg2", "fv1dg2", "accdg2"):
        case = tmp_path / solver
        case.mkdir()
        for f in here.iterdir():
            if f.is_file():
                shutil.copy(f, case / f.name)
        assert main(["run", str(case / "dg2_dam.toml"), "--solver", solver]) == 0
        out = case / "results"
        stats = json.loads(next(out.glob("*.stats.json")).read_text())
        # all three use the compiled kernel when a compiler is present, else numpy
        assert stats["solver"] == solver
        assert stats["backend"] in ("numpy", "cpu")
        assert stats["max_speed_m_s"] > 0.1, (solver, stats["max_speed_m_s"])
        assert abs(stats["mass_error_m3"]) < 1e-6, (solver, stats["mass_error_m3"])
        mx = np.loadtxt(next(out.glob("*.max")), skiprows=6)
        assert (mx[:, 5:] > 0.01).any(), solver        # water crossed the dam at col 5


def test_cli_dg2_cpu_backend(tmp_path):
    """--backend cpu runs all three solvers (dg2 and both hybrids) on the compiled kernel
    and reports backend=cpu. Skipped when no C++ compiler is available."""
    import shutil
    from pathlib import Path

    import pytest

    from segais.cli import main

    try:
        from segais.dg2.cpu import load_library
        load_library()
    except Exception:
        pytest.skip("no C++ compiler for the DG2 CPU build")

    here = Path(__file__).parent.parent / "examples"
    for solver in ("dg2", "fv1dg2", "accdg2"):
        case = tmp_path / solver
        case.mkdir()
        for f in here.iterdir():
            if f.is_file():
                shutil.copy(f, case / f.name)
        assert main(["run", str(case / "dg2_dam.toml"), "--solver", solver,
                     "--backend", "cpu"]) == 0
        import json
        stats = json.loads(next((case / "results").glob("*.stats.json")).read_text())
        assert stats["backend"] == "cpu", (solver, stats["backend"])
        assert abs(stats["mass_error_m3"]) < 1e-6, (solver, stats["mass_error_m3"])


if __name__ == "__main__":
    import pytest, sys
    sys.exit(pytest.main([__file__, "-v"]))
