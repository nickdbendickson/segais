"""COA / COC / COH (segais.co, Boann 8.3.8) on a small dam-break deck, CPU build."""
import json
import shutil

import numpy as np
import pytest

from segais.cli import main
from segais.co import SOLVERS, run_par

pytestmark = pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("g++") is None
    and shutil.which("clang++") is None, reason="no C++ compiler for the CPU build")

HDR = "ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize 5\nNODATA_value -9999\n"


def _deck(tmp_path, root="run"):
    ny, nx = 20, 30
    y, x = np.mgrid[0:ny, 0:nx]
    z = 100.0 - 0.02 * x + 0.3 * np.abs(y - ny / 2) / ny
    h = np.zeros_like(z)
    h[:, :8] = 2.0                      # a 2 m reservoir on the left
    for name, a in (("dem.asc", z), ("start.asc", h)):
        with open(tmp_path / name, "w") as f:
            f.write(HDR.format(nx=nx, ny=ny))
            np.savetxt(f, a, fmt="%.4f")
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nstartfile start.asc\nfpfric 0.04\nsim_time 120.0\n"
        f"initial_tstep 1.0\nmassint 30.0\nsaveint 200.0\ndirroot out\nresroot {root}\n")
    return tmp_path / "run.par"


def _max(tmp_path, root="run"):
    return np.loadtxt(tmp_path / "out" / f"{root}.max", skiprows=6)


@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_co_solver_runs_and_conserves_mass(tmp_path, solver):
    par = _deck(tmp_path)
    stats = run_par(str(par), solver=solver, backend="cpu")
    assert stats["steps"] > 0
    hmax = _max(tmp_path)
    assert np.all(np.isfinite(hmax)) and hmax.max() > 1.0
    vol = 2.0 * 8 * 20 * 25.0
    assert abs(stats["mass_error_m3"]) < 1e-3 * vol


def test_co_switches_change_the_answer(tmp_path):
    out = {}
    for s in ("acc", "coa", "coc", "coh"):
        d = tmp_path / s
        d.mkdir()
        run_par(str(_deck(d)), solver=s, backend="cpu")
        out[s] = _max(d)
    for s in ("coa", "coc", "coh"):
        assert not np.array_equal(out[s], out["acc"]), s
    assert not np.array_equal(out["coa"], out["coc"])


def test_co_is_repeatable(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    run_par(str(_deck(a)), solver="coh", backend="cpu")
    run_par(str(_deck(b)), solver="coh", backend="cpu")
    assert np.array_equal(_max(a), _max(b))


def test_cli_routes_co_solver(tmp_path):
    par = _deck(tmp_path)
    assert main(["run", str(par), "--solver", "coc", "--backend", "cpu"]) == 0
    stats = json.loads((tmp_path / "out" / "run.stats.json").read_text())
    assert stats["steps"] > 0
    assert (tmp_path / "out" / "run.max").is_file()


def test_unknown_co_solver():
    with pytest.raises(ValueError):
        run_par("x.par", solver="cos")
