"""Compiled HYB CPU backend: close() is idempotent, and a short run finishes."""
import inspect
import tempfile
from pathlib import Path

import numpy as np

from segais.kernel.deckio import _write_asc
from segais.kernel.engine_hyb import run_par
from segais.kernel.hyb_backend import make_backend
from segais import cli as cli_mod


def test_hyb_cpu_close_idempotent():
    bk = make_backend("cpu")
    bk.close()
    bk.close()  # must not raise


def test_hyb_cpu_smoke():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dem = np.full((5, 5), 100.0)
        dem[2, 2] = 99.0
        start = np.zeros((5, 5))
        start[2, 2] = 0.5
        _write_asc(str(td / "dem.asc"), dem, 0.0, 0.0, 30.0)
        _write_asc(str(td / "start.asc"), start, 0.0, 0.0, 30.0)
        (td / "run.par").write_text(
            "demfile dem.asc\n"
            "startfile start.asc\n"
            "fpfric 0.05\n"
            "sim_time 10\n"
            "initial_tstep 1.0\n"
            "cfl 0.5\n"
            "dirroot results\n"
            "resroot smoke\n"
        )
        stats = run_par(str(td / "run.par"), backend="cpu")
        assert stats["steps"] > 0
        assert "CPU" in stats["backend"]
        assert np.isfinite(stats["mass_error_m3"])


def test_cli_backend_default_is_auto():
    src = inspect.getsource(cli_mod.main)
    assert 'default="auto"' in src
    assert 'default="numpy"' not in src
