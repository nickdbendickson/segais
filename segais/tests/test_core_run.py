"""segais.core.run_deck: deck files in, rasters and stats.json out."""
import json

import numpy as np
import pytest

from segais.core import SOLVERS, run_deck
from segais.loaders import load_par

from _core_util import BACKENDS


def _write_asc(path, a, dx, nodata=-9999.0):
    ny, nx = a.shape
    with open(path, "w") as f:
        f.write(f"ncols {nx}\nnrows {ny}\nxllcorner 0.0\nyllcorner 0.0\n"
                f"cellsize {dx}\nNODATA_value {nodata}\n")
        np.savetxt(f, a, fmt="%.6f")


def _read_asc(path):
    with open(path) as f:
        hdr = [f.readline() for _ in range(6)]
        return np.loadtxt(f, ndmin=2), hdr


def test_solver_table():
    assert sorted(SOLVERS) == ["acc", "coa", "coc", "coh", "hyb"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_run_deck_from_par(tmp_path, backend):
    ny, nx, dx = 10, 14, 10.0
    z = np.tile(np.linspace(1.0, 0.0, nx), (ny, 1))
    z[0, 0] = -9999.0
    _write_asc(tmp_path / "dem.asc", z, dx)
    (tmp_path / "run.bci").write_text("P 15.0 85.0 QVAR in1\nE 0 100 FREE\n")
    (tmp_path / "run.bdy").write_text("bdy\nin1\n3 seconds\n0.0 0\n2.0 50\n2.0 1000\n")
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nfpfric 0.04\nsim_time 300\ninitial_tstep 5\ncfl 0.7\n"
        "bcifile run.bci\nbdyfile run.bdy\ninittm_depth 0.01\nsaveint 100\n"
        "dirroot res\nresroot case\n")
    deck = load_par(tmp_path / "run.par")
    out = tmp_path / "out"
    st = run_deck(deck, "coc", backend=backend, out_dir=out)
    for ext in ("max", "maxVc", "inittm", "maxtm", "stats.json"):
        assert (out / f"case.{ext}").is_file(), ext
    for k in (1, 2, 3):
        assert (out / f"case-{k:04d}.wd").is_file()
    js = json.loads((out / "case.stats.json").read_text())
    for key in ("steps", "wall_s", "t_end_s", "min_dt_s", "vol_in_m3", "vol_out_m3",
                "final_volume_m3", "mass_error_m3", "max_depth_m", "max_velocity_mps",
                "solver", "backend", "lia_check"):
        assert key in js, key
    assert js["solver"] == "coc" and js["backend"] == backend
    assert js["t_end_s"] == 300.0
    assert st["vol_in_m3"] > 0
    assert abs(st["mass_error_m3"]) / st["vol_in_m3"] < 1e-9
    hmax, hdr = _read_asc(out / "case.max")
    assert hdr[0].split() == ["ncols", str(nx)] and hmax.shape == (ny, nx)
    assert hmax[0, 0] == -9999.0
    assert hmax[1, 1] > 0
    inittm, _ = _read_asc(out / "case.inittm")
    assert inittm[1, 1] > 0 and (inittm == -9999.0).any()


def test_run_deck_rejects_unknown_solver(tmp_path):
    from segais.deck import Deck
    d = Deck(z=np.zeros((3, 3)), n=np.full((3, 3), 0.03), dx=1.0, sim_time=1.0)
    with pytest.raises(ValueError):
        run_deck(d, "nope", backend="numpy", out_dir=tmp_path)


def test_experimental_flags():
    from segais.core.params import get_solver
    # HYB is back as an experimental Froude-switched solver (hybrid-solvers branch)
    assert get_solver("hyb").experimental
    assert get_solver("coa").experimental and get_solver("coh").experimental
    assert not get_solver("acc").experimental and not get_solver("coc").experimental
