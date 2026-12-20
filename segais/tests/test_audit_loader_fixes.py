"""Fixes from the 2026-12-19 adversarial audit (issues #40 to #45): the NIT auto backend
falls back to NumPy, strict .bci / .bdy parsing, auxiliary-grid georeferencing, saveint and
--roughness overrides."""
import json

import numpy as np
import pytest

from segais.cli import main

HDR = "ncols {nx}\nnrows {ny}\nxllcorner {xll}\nyllcorner {yll}\ncellsize {dx}\nNODATA_value -9999\n"


def _asc(path, a, dx=10.0, xll=0.0, yll=0.0):
    a = np.asarray(a, float)
    with open(path, "w") as f:
        f.write(HDR.format(nx=a.shape[1], ny=a.shape[0], xll=xll, yll=yll, dx=dx))
        np.savetxt(f, a, fmt="%.4f")


def _wet_par(tmp_path, extra=""):
    """A 4 x 6 deck with a block of water, so NIT has something to move."""
    z = np.zeros((4, 6))
    h = np.zeros_like(z)
    h[:, :2] = 0.5
    _asc(tmp_path / "dem.asc", z)
    _asc(tmp_path / "start.asc", h)
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nstartfile start.asc\nz_units m\nxy_units m\nfpfric 0.05\n"
        "sim_time 20.0\ninitial_tstep 1.0\ndirroot out\nresroot run\n" + extra)
    return tmp_path / "run.par"


# --- #40: --backend auto must fall back to NumPy when the kernel cannot be built ------------

def test_nit_auto_backend_falls_back_when_the_kernel_will_not_build(tmp_path, monkeypatch,
                                                                    capsys):
    """Without a C++ compiler the default `--backend auto` used to abort with BackendError
    from the first speeds() call; it must run on NumPy and say so."""
    from segais.kernel import cpu_backend, nit_backend
    monkeypatch.setattr(cpu_backend, "find_compiler", lambda: None)
    monkeypatch.setattr(nit_backend, "_LIB", None)        # forget any library built earlier
    par = _wet_par(tmp_path)
    assert main(["run", str(par), "--solver", "nit"]) == 0
    st = json.loads((tmp_path / "out" / "run.stats.json").read_text())
    assert st["backend"] == "numpy"
    assert "no working C++ compiler" in st["backend_note"]
    assert st["steps"] > 0 and st["max_depth_m"] > 0.0
    out, err = capsys.readouterr()
    assert "using numpy" in err and "backend numpy" in out
    # an explicit --backend cpu still fails loudly
    with pytest.raises(cpu_backend.BackendError, match="no working C\\+\\+ compiler"):
        main(["run", str(par), "--solver", "nit", "--backend", "cpu"])
