"""Guards added after the Dec-2026 audit:

  * the DEM-unit contract in the loaders (resolve_units): Segais solves in metres,
    so a feet declaration is refused and an undeclared unit warns and is recorded;
  * the 32-bit grid-index guard for the native kernels (_limits.check_grid_index_safe).
"""
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from segais._limits import INT32_MAX, check_grid_index_safe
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


def _demdir(td):
    _write_asc(td / "dem.asc", np.array([[100.0, 100.5], [99.5, 100.0]]))
    return td


def test_feet_declaration_is_refused_par():
    with tempfile.TemporaryDirectory() as td:
        td = _demdir(Path(td))
        (td / "run.par").write_text("demfile dem.asc\nz_units feet\nsim_time 10\n")
        with pytest.raises(ValueError, match="feet"):
            load_par(td / "run.par")


def test_feet_declaration_is_refused_toml():
    with tempfile.TemporaryDirectory() as td:
        td = _demdir(Path(td))
        (td / "run.toml").write_text('[domain]\ndem = "dem.asc"\nxy_units = "us-ft"\n')
        with pytest.raises(ValueError, match="feet"):
            load_toml(td / "run.toml")


def test_unknown_unit_is_refused():
    with tempfile.TemporaryDirectory() as td:
        td = _demdir(Path(td))
        (td / "run.par").write_text("demfile dem.asc\nz_units cubits\nsim_time 10\n")
        with pytest.raises(ValueError, match="unrecognised"):
            load_par(td / "run.par")


def test_undeclared_units_warn_and_record_assumption():
    with tempfile.TemporaryDirectory() as td:
        td = _demdir(Path(td))
        (td / "run.par").write_text("demfile dem.asc\nsim_time 10\n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d = load_par(td / "run.par")
        assert any("assuming metres" in str(w.message) for w in caught)
        assert d.z_units == "metres (assumed; unverified)"
        assert d.xy_units == "metres (assumed; unverified)"


def test_declared_metres_is_silent_and_recorded():
    with tempfile.TemporaryDirectory() as td:
        td = _demdir(Path(td))
        (td / "run.par").write_text(
            "demfile dem.asc\nz_units metres\nxy_units m\nsim_time 10\n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d = load_par(td / "run.par")
        assert not caught, [str(w.message) for w in caught]
        assert d.z_units == "metres (declared)"
        assert d.xy_units == "metres (declared)"


def test_units_stamped_into_stats_json():
    """A full NIT run records the resolved unit basis in stats.json."""
    from segais.cli import main
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_asc(td / "dem.asc", np.zeros((2, 2)), dx=30.0)
        (td / "in.bdy").write_text("c\nbreach\n2 seconds\n4.0 0\n4.0 10\n")
        (td / "in.bci").write_text("P 15 45 QVAR breach\nE 0 60 FREE\n")
        (td / "run.par").write_text(
            "demfile dem.asc\nbcifile in.bci\nbdyfile in.bdy\nz_units metres\n"
            "xy_units metres\nfpfric 0.035\nsim_time 10\ninitial_tstep 5\ncfl 0.5\n"
            "dirroot results\nresroot run\n")
        rc = main(["run", str(td / "run.par"), "--solver", "nit", "--backend", "numpy"])
        assert rc == 0
        stats = json.loads((td / "results" / "run.stats.json").read_text())
        assert stats["z_units"] == "metres (declared)"
        assert stats["xy_units"] == "metres (declared)"


def test_index_guard_passes_for_normal_grids():
    # A statewide 30 m grid and a dam-break fine grid both sit well under the limit.
    check_grid_index_safe(20_000, 20_000)       # 4e8 cells
    check_grid_index_safe(1, 1)


def test_index_guard_refuses_oversized_grid():
    # Pure arithmetic — no array is allocated. ny*(nx+1) just over INT32_MAX.
    big = 46_400          # 46400^2 ~= 2.15e9 > 2^31-1
    assert big * (big + 1) >= INT32_MAX
    with pytest.raises(ValueError, match="32-bit index limit"):
        check_grid_index_safe(big, big)


def test_index_guard_rejects_nonpositive():
    with pytest.raises(ValueError, match="positive"):
        check_grid_index_safe(0, 10)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS:", name)
