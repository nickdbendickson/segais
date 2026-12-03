"""Smoke test: .par and .toml loaders produce the same Deck."""
import tempfile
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


if __name__ == "__main__":
    test_par_and_toml_agree()
