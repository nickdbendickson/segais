"""Smoke test: .par and .toml loaders produce the same Deck."""
import tempfile
import json
from pathlib import Path

import numpy as np

from segais.loaders.par import load_par
from segais.loaders.toml import load_toml


def _write_asc(path, data, xll=0.0, yll=0.0, dx=30.0, nodata=-9999.0):
    ny, nx = data.shape
    header = (
        f"ncols {nx}\nnrows {ny}\nxllcorner {xll}\nyllcorner {yll}\n"
        f"cellsize {dx}\nNODATA_value {nodata}\n"
    )
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, data, fmt="%.3f")


def test_par_and_toml_agree():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dem = np.array([[100.0, 100.5], [99.5, 100.0]], dtype=np.float64)
        _write_asc(td / "dem.asc", dem)

        (td / "run.par").write_text(
            "demfile dem.asc\n"
            "fpfric 0.06\n"
            "sim_time 3600\n"
            "initial_tstep 5.0\n"
            "cfl 0.4\n"
            "inittm_depth 0.03\n"
            "dirroot results\n"
            "resroot test\n"
        )
        (td / "run.toml").write_text(
            "[domain]\n"
            'dem = "dem.asc"\n'
            "roughness = 0.06\n"
            "arrival_depth = 0.03\n"
            "\n"
            "[time]\n"
            "sim_time = 3600.0\n"
            "initial_tstep = 5.0\n"
            "cfl = 0.4\n"
            "\n"
            "[output]\n"
            'dirroot = "results"\n'
            'resroot = "test"\n'
        )

        d_par = load_par(td / "run.par")
        d_toml = load_toml(td / "run.toml")

        assert d_par.z.shape == d_toml.z.shape == (2, 2)
        assert np.allclose(d_par.z, d_toml.z)
        assert np.allclose(d_par.n, d_toml.n)
        assert d_par.dx == d_toml.dx == 30.0
        assert d_par.sim_time == d_toml.sim_time == 3600.0
        assert d_par.cfl == d_toml.cfl == 0.4
        assert d_par.arr_depth == d_toml.arr_depth == 0.03
        assert d_par.free == d_toml.free == set()
        assert len(d_par.sources) == len(d_toml.sources) == 0
        print("PASS: .par and .toml produce identical Deck")


def test_lisflood_qvar_inflow_and_ignored_keywords():
    """Absaraka's .bci/.bdy form: P QVAR, value-then-time, and the four keywords
    the strict loader used to reject."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dem = np.zeros((2, 2))
        _write_asc(td / "dem.asc", dem, dx=30.0)
        (td / "in.bdy").write_text(
            "comment\n"
            "breach\n"
            "2 seconds\n"
            "4.0 0\n"
            "4.0 10\n"
        )
        (td / "in.bci").write_text(
            "P 15 45 QVAR breach\n"
            "E 0 60 FREE\n"
        )
        (td / "run.par").write_text(
            "demfile dem.asc\n"
            "bcifile in.bci\n"
            "bdyfile in.bdy\n"
            "fpfric 0.035\n"
            "sim_time 10\n"
            "initial_tstep 5\n"
            "cfl 0.5\n"
            "acceleration\n"
            "hazard\n"
            "elevoff 0\n"
            "depthoff 0\n"
            "dirroot results\n"
            "resroot run\n"
        )
        d = load_par(td / "run.par")
        assert d.free == {"E"}
        assert len(d.sources) == 1
        j, i, series = d.sources[0]
        # ytop = 60, y = 45 -> row 0; x = 15 -> col 0
        assert (j, i) == (0, 0)
        assert abs(float(series.values[0]) - 4.0) < 1e-12
        assert abs(float(series.times[1]) - 10.0) < 1e-12
        assert abs(float(d.n[0, 0]) - 0.035) < 1e-12

        from segais.cli import main
        rc = main(["run", str(td / "run.par"), "--solver", "nit", "--backend", "numpy"])
        assert rc == 0
        mx = (td / "results" / "run.max").read_text().splitlines()
        assert any(line.startswith("ncols") for line in mx)
        body = np.loadtxt(td / "results" / "run.max", skiprows=6)
        assert float(body.max()) > 0.0
        assert (td / "results" / "run.maxVc").is_file()
        stats = json.loads((td / "results" / "run.stats.json").read_text())
        assert stats["vol_in_m3"] > 0.0
        assert stats["max_depth_m"] > 0.0
        assert stats["steps"] >= 2
        print("PASS: QVAR inflow wets the cell and writes run.max")


if __name__ == "__main__":
    test_par_and_toml_agree()
    test_lisflood_qvar_inflow_and_ignored_keywords()
