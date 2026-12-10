"""Fixes from the 2026-12-03 audit: NIT no-data walls, NIT FREE edges, TOML decks on
the core keep every input and write their rasters, NIT build cache."""
import json
import os

import numpy as np
import pytest

from segais.cli import main
from segais.kernel.cpu_backend import find_compiler

HDR = "ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999\n"
HAVE_CXX = find_compiler() is not None


def _asc(path, a):
    with open(path, "w") as f:
        f.write(HDR.format(nx=a.shape[1], ny=a.shape[0]))
        np.savetxt(f, a, fmt="%.4f")


def _grid(path, a):
    return np.loadtxt(path, skiprows=6)


@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_nit_nodata_cell_is_a_wall(tmp_path, backend):
    if backend == "cpu" and not HAVE_CXX:
        pytest.skip("no C++ compiler")
    z = np.full((6, 10), 10.0)
    z[:, :3] = 9.0
    z[3, 6] = -9999.0
    h = np.zeros_like(z)
    h[:, 4:9] = 1.0
    h[3, 6] = 0.0
    _asc(tmp_path / "dem.asc", z)
    _asc(tmp_path / "start.asc", h)
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nstartfile start.asc\nfpfric 0.05\nsim_time 300.0\n"
        "initial_tstep 1.0\ndirroot out\nresroot run\n")
    assert main(["run", str(tmp_path / "run.par"), "--solver", "nit",
                 "--backend", backend]) == 0
    st = json.loads((tmp_path / "out" / "run.stats.json").read_text())
    vol0 = 1.0 * 5 * 6 * 100.0 - 100.0
    assert abs(st["mass_error_m3"]) < 1e-6 * vol0
    assert st["max_depth_m"] < 2.0            # was 3944 m: the -9999 cell was a pit
    hmax = _grid(tmp_path / "out" / "run.max", None)
    assert hmax[3, 6] == -9999.0
    assert st["backend"] == backend


def test_nit_free_edge_drains_and_balances(tmp_path):
    y, x = np.mgrid[0:5, 0:12]
    z = 10.0 - 0.05 * x + 0.0 * y
    h = np.zeros_like(z)
    h[:, :4] = 1.0
    _asc(tmp_path / "dem.asc", z)
    _asc(tmp_path / "start.asc", h)
    (tmp_path / "run.bci").write_text("E 0 50 FREE\n")
    base = ("demfile dem.asc\nstartfile start.asc\nfpfric 0.03\nsim_time 900.0\n"
            "initial_tstep 1.0\ndirroot out\n")
    (tmp_path / "free.par").write_text(base + "resroot free\nbcifile run.bci\n")
    (tmp_path / "closed.par").write_text(base + "resroot closed\n")
    for name in ("free", "closed"):
        assert main(["run", str(tmp_path / f"{name}.par"), "--solver", "nit",
                     "--backend", "numpy"]) == 0
    free = json.loads((tmp_path / "out" / "free.stats.json").read_text())
    closed = json.loads((tmp_path / "out" / "closed.stats.json").read_text())
    assert free["free_edges"] == "E" and closed["free_edges"] == ""
    assert free["vol_out_m3"] > 0.3 * 2000.0
    assert closed["vol_out_m3"] == 0.0
    assert free["final_volume"] < closed["final_volume"] - free["vol_out_m3"] * 0.99
    assert abs(free["mass_error_m3"]) < 1e-6 * 2000.0


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
@pytest.mark.parametrize("solver", ["coc", "coa"])
def test_toml_deck_matches_par_deck(tmp_path, solver):
    """A TOML deck must run exactly like the .par it describes (inflow, n grid, start,
    FREE edge) and write its rasters next to the deck."""
    y, x = np.mgrid[0:8, 0:14]
    z = 50.0 - 0.02 * x + 0.01 * np.abs(y - 4)
    n = np.where(x < 7, 0.03, 0.08)
    h = np.zeros_like(z)
    h[2:6, :2] = 0.5
    _asc(tmp_path / "dem.asc", z)
    _asc(tmp_path / "n.asc", n)
    _asc(tmp_path / "start.asc", h)
    (tmp_path / "run.bci").write_text("P 15 45 QVAR up\nE 0 80 FREE\n")
    (tmp_path / "run.bdy").write_text("inflow\nup\n3 seconds\n0.0 0\n2.0 100\n0.5 400\n")
    (tmp_path / "a.par").write_text(
        "demfile dem.asc\nmanningfile n.asc\nfpfric 0.05\nstartfile start.asc\n"
        "bcifile run.bci\nbdyfile run.bdy\nsim_time 400.0\ninitial_tstep 1.0\n"
        "saveint 1000.0\ndirroot pout\nresroot run\n")
    (tmp_path / "b.toml").write_text(
        '[domain]\ndem = "dem.asc"\nroughness = 0.05\nroughness_file = "n.asc"\n'
        'start = "start.asc"\n[time]\nsim_time = 400.0\ninitial_tstep = 1.0\n'
        '[sources]\nbci = "run.bci"\nbdy = "run.bdy"\n'
        '[output]\nsaveint = 1000.0\ndirroot = "tout"\nresroot = "run"\n')
    assert main(["run", str(tmp_path / "a.par"), "--solver", solver, "--backend", "cpu"]) == 0
    assert main(["run", str(tmp_path / "b.toml"), "--solver", solver, "--backend", "cpu"]) == 0
    a = _grid(tmp_path / "pout" / "run.max", None)
    b = _grid(tmp_path / "tout" / "run.max", None)
    assert a.max() > 0.1
    np.testing.assert_allclose(b, a, atol=2e-3)


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
def test_nit_cpu_library_is_cached_per_source(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    from segais.kernel import cpu_backend, nit_backend
    out = cpu_backend.compile_cached("nit", str(nit_backend.SRC), [str(nit_backend.SRC)])
    assert out.startswith(str(tmp_path / "segais"))
    assert os.path.isfile(out)
    assert cpu_backend.compile_cached("nit", str(nit_backend.SRC),
                                      [str(nit_backend.SRC)]) == out
    assert not [p for p in os.listdir(tmp_path / "segais") if p.endswith(".tmp")]


def test_find_compiler_skips_headerless_cxx():
    """PATH presence of `c++` is not enough; the probe must compile with the stdlib."""
    import shutil

    from segais.kernel.cpu_backend import _cxx_smoke

    cxx = find_compiler()
    assert cxx is not None and os.path.isfile(cxx) and _cxx_smoke(cxx)
    path_cpp = shutil.which("c++")
    if path_cpp and not _cxx_smoke(path_cpp):
        assert os.path.realpath(cxx) != os.path.realpath(path_cpp)


@pytest.mark.parametrize("solver", ["nit", "acc"])
def test_arrival_and_snapshots_in_hours(tmp_path, solver):
    """NIT writes .inittm / .maxtm (hours) and saveint snapshots like the core solvers, so
    runs can be compared at matching times."""
    z = np.full((4, 12), 10.0) - 0.01 * np.arange(12)[None, :]
    h = np.zeros_like(z)
    h[:, :3] = 1.0
    _asc(tmp_path / "dem.asc", z)
    _asc(tmp_path / "start.asc", h)
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nstartfile start.asc\nfpfric 0.03\nsim_time 1800.0\n"
        "initial_tstep 2.0\nsaveint 600\ninittm_depth 0.01\ndirroot out\nresroot run\n")
    assert main(["run", str(tmp_path / "run.par"), "--solver", solver,
                 "--backend", "numpy"]) == 0
    arr = _grid(tmp_path / "out" / "run.inittm", None)
    tmx = _grid(tmp_path / "out" / "run.maxtm", None)
    assert arr[0, 0] == 0.0                              # wet at the start
    wet = arr[arr != -9999.0]
    assert 0.0 < wet.max() <= 0.5                        # hours, not seconds
    assert (arr[0, 3:] > 0).any() and tmx.max() <= 0.5
    snaps = sorted((tmp_path / "out").glob("run-*.wd"))
    assert [p.name for p in snaps] == ["run-0001.wd", "run-0002.wd", "run-0003.wd"]
