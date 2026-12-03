"""Short end-to-end smoke: NumPy reference path on a flat 5x5 deck."""
import tempfile
from pathlib import Path

import numpy as np

from segais.kernel.deckio import _write_asc
from segais.kernel.engine_hyb import run_par


def test_numpy_smoke():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dem = np.full((5, 5), 100.0)
        dem[2, 2] = 99.0
        _write_asc(str(td / "dem.asc"), dem, 0.0, 0.0, 30.0)
        (td / "run.par").write_text(
            "demfile dem.asc\n"
            "fpfric 0.05\n"
            "sim_time 10\n"
            "initial_tstep 1.0\n"
            "cfl 0.5\n"
            "dirroot results\n"
            "resroot smoke\n"
        )
        stats = run_par(str(td / "run.par"), backend="numpy")
        assert stats["steps"] == 10
        assert stats["mass_error_m3"] == 0.0
        assert stats["backend"] == "NumPy (reference)"
        print("PASS: NumPy end-to-end", stats["steps"], "steps, mass error 0")


if __name__ == "__main__":
    test_numpy_smoke()
