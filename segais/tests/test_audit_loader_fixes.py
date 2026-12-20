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


# --- #41: every .bci line is either understood or refused ---------------------------------

def _bci_par(tmp_path, bci, bdy="comment\ninflow\n2 seconds\n4.0 0\n4.0 10\n"):
    """A 2 x 2 DEM at 30 m (edges run 0 to 60 m) with the given .bci / .bdy."""
    _asc(tmp_path / "dem.asc", np.zeros((2, 2)), dx=30.0)
    (tmp_path / "in.bci").write_text(bci)
    (tmp_path / "in.bdy").write_text(bdy)
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nz_units m\nxy_units m\nbcifile in.bci\nbdyfile in.bdy\n"
        "sim_time 10\ninitial_tstep 1\n")
    return tmp_path / "run.par"


@pytest.mark.parametrize("line,msg", [
    ("E 0 60 QVAR inflow\n", "edge boundary 'QVAR' is not supported"),
    ("N 0 60 QFIX 2.0\n", "edge boundary 'QFIX' is not supported"),
    ("N 0 60 HFIX 310.2\n", "edge boundary 'HFIX' is not supported"),
    ("P 15 45 HFIX 3.0\n", "point boundary 'HFIX' is not supported"),
    ("P 15 45 HVAR stage\n", "point boundary 'HVAR' is not supported"),
    ("P 15 45 QVAR\n", "a point source needs"),
    ("E 0 60 FREE 0.001\n", "FREE takes no value"),
    ("N 0 30 FREE\n", "whole edges only"),           # half the north edge
    ("W 30 60 FREE\n", "whole edges only"),          # half the west edge
    ("P abc 45 QVAR inflow\n", "'abc' is not a number"),
    ("boundary stuff here now\n", "unrecognised boundary line"),
    ("E\n", "an edge line needs"),
])
def test_unsupported_or_malformed_bci_line_is_refused(tmp_path, line, msg):
    """These lines used to be dropped without a word, so the deck ran with no inflow or a
    closed edge (the module docstring promises 'anything else raises')."""
    from segais.loaders import load_par
    with pytest.raises(ValueError, match=msg) as e:
        load_par(_bci_par(tmp_path, "P 15 45 QVAR inflow\n" + line))
    assert "in.bci line 2" in str(e.value)


def test_supported_bci_forms_load(tmp_path):
    """QVAR, QFIX (a fixed flow, m2/s like a .bdy value), FREE with or without a span that
    covers the edge, CLOSED (the default) and the plain `x y name` form."""
    from segais.loaders import load_par
    d = load_par(_bci_par(tmp_path,
                          "# comment\nP 15 45 QVAR inflow\nP 45 15 QFIX 2.5\n"
                          "E 0 60 FREE\nw free\nN 0 60 CLOSED\n15 15 inflow\n"))
    assert d.free == {"E", "W"}
    assert [(j, i) for j, i, _ in d.sources] == [(0, 0), (1, 1), (1, 0)]
    fixed = d.sources[1][2]
    assert fixed.times.tolist() == [0.0] and fixed.values.tolist() == [2.5]
    # a fixed source is held at its value for all time (np.interp on one point)
    assert float(np.interp(1e6, fixed.times, fixed.values)) == 2.5
    assert d.sources[0][2] is d.sources[2][2]       # both QVAR lines share the .bdy series


def test_qfix_source_adds_water_in_a_run(tmp_path):
    """A QFIX line is a real inflow: q * dt * dx per step, as for a QVAR series."""
    z = np.zeros((3, 3))
    _asc(tmp_path / "dem.asc", z)
    (tmp_path / "in.bci").write_text("P 15 15 QFIX 0.2\n")
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nz_units m\nxy_units m\nbcifile in.bci\nfpfric 0.05\n"
        "sim_time 10\ninitial_tstep 1\ndirroot out\nresroot run\n")
    assert main(["run", str(tmp_path / "run.par"), "--solver", "nit", "--backend", "numpy"]) == 0
    st = json.loads((tmp_path / "out" / "run.stats.json").read_text())
    assert st["vol_in_m3"] == pytest.approx(0.2 * 10.0 * 10.0)   # q * sim_time * dx
    assert abs(st["mass_error_m3"]) < 1e-9


# --- #42: the .bdy time unit is read, not defaulted ------------------------------------------

@pytest.mark.parametrize("unit,scale", [
    ("seconds", 1.0), ("second", 1.0), ("sec", 1.0), ("secs", 1.0), ("s", 1.0),
    ("minutes", 60.0), ("minute", 60.0), ("min", 60.0), ("mins", 60.0),
    ("hours", 3600.0), ("Hours", 3600.0), ("hour", 3600.0), ("hrs", 3600.0), ("hr", 3600.0),
    ("h", 3600.0), ("HOURS", 3600.0),
    ("days", 86400.0), ("day", 86400.0), ("d", 86400.0),
])
def test_bdy_time_units_are_scaled(tmp_path, unit, scale):
    """`25 hour` / `25 hrs` used to be read as 25 seconds (3600x too fast)."""
    from segais.loaders.par import _read_bdy
    (tmp_path / "x.bdy").write_text(f"c\nin\n2 {unit}\n1.0 0\n2.0 24\n")
    assert _read_bdy(tmp_path / "x.bdy")["in"].times.tolist() == [0.0, 24.0 * scale]


@pytest.mark.parametrize("unit", ["hrz", "fortnights", "24", "metres", "houres"])
def test_unknown_bdy_time_unit_is_refused(tmp_path, unit):
    from segais.loaders.par import _read_bdy
    (tmp_path / "x.bdy").write_text(f"c\nin\n2 {unit}\n1.0 0\n2.0 24\n")
    with pytest.raises(ValueError, match=f"unknown time unit '{unit}'.*seconds, minutes, "
                                         "hours or days"):
        _read_bdy(tmp_path / "x.bdy")


def test_bdy_without_a_unit_word_is_seconds(tmp_path):
    from segais.loaders.par import _read_bdy
    (tmp_path / "x.bdy").write_text("c\nin\n2\n1.0 0\n2.0 24\n")
    assert _read_bdy(tmp_path / "x.bdy")["in"].times.tolist() == [0.0, 24.0]


# --- #43: auxiliary grids must be registered to the DEM -------------------------------------

def _aux_toml(tmp_path, key, grid, extra=""):
    _asc(tmp_path / "dem.asc", np.zeros((4, 4)), dx=10.0, xll=1000.0, yll=5000.0)
    (tmp_path / "run.toml").write_text(
        f'[domain]\ndem = "dem.asc"\nz_units = "m"\nxy_units = "m"\n{key} = "{grid}"\n'
        + extra + "[time]\nsim_time = 10\n")
    return tmp_path / "run.toml"


@pytest.mark.parametrize("key,what,shape,dx,xll,yll,extra,bad", [
    ("roughness_file", "roughness grid", (4, 4), 10.0, 1010.0, 5000.0, "", "xllcorner 1010"),
    ("roughness_file", "roughness grid", (4, 4), 10.0, 1000.0, 4995.0, "", "yllcorner 4995"),
    ("roughness_file", "roughness grid", (4, 4), 3.0, 1000.0, 5000.0, "", "cellsize 3"),
    ("start", "start grid", (4, 4), 10.0, 1000.0, 5010.0, "", "yllcorner 5010"),
    ("start", "start grid", (4, 4), 20.0, 1000.0, 5000.0, "", "cellsize 20"),
    ("dem_fine", "fine DEM", (8, 8), 5.0, 1005.0, 5000.0, "r = 2\n", "xllcorner 1005"),
    ("dem_fine", "fine DEM", (8, 8), 10.0, 1000.0, 5000.0, "r = 2\n", "cellsize 10"),
])
def test_misregistered_auxiliary_grid_is_refused(tmp_path, key, what, shape, dx, xll, yll,
                                                 extra, bad):
    """Same shape as the DEM (or ny*r x nx*r), different origin or cell size: the loader
    used to keep only the array, so the values landed in the wrong cells."""
    from segais.loaders import load_toml
    _asc(tmp_path / "g.asc", np.full(shape, 0.05), dx=dx, xll=xll, yll=yll)
    with pytest.raises(ValueError, match=f"the {what} is not registered to the DEM") as e:
        load_toml(_aux_toml(tmp_path, key, "g.asc", extra))
    assert bad in str(e.value) and "g.asc" in str(e.value)


def test_registered_auxiliary_grids_load(tmp_path):
    """Matching georeference, including a rounding-level difference, still loads; the fine
    DEM's cellsize is dx / r."""
    from segais.loaders import load_toml
    _asc(tmp_path / "n.asc", np.full((4, 4), 0.08), dx=10.0, xll=1000.0000001, yll=5000.0)
    _asc(tmp_path / "f.asc", np.zeros((8, 8)), dx=5.0, xll=1000.0, yll=5000.0)
    d = load_toml(_aux_toml(tmp_path, "roughness_file", "n.asc",
                            'dem_fine = "f.asc"\nr = 2\n'))
    assert np.all(d.n == 0.08) and d.z_fine.shape == (8, 8) and d.dx_fine == 5.0


def test_dx_fine_must_match_the_fine_grid(tmp_path):
    from segais.loaders import load_toml
    _asc(tmp_path / "f.asc", np.zeros((8, 8)), dx=5.0, xll=1000.0, yll=5000.0)
    with pytest.raises(ValueError, match="dx_fine = 2.5 but"):
        load_toml(_aux_toml(tmp_path, "dem_fine", "f.asc", "r = 2\ndx_fine = 2.5\n"))


def test_par_deck_refuses_a_misregistered_grid_too(tmp_path):
    from segais.loaders import load_par
    _asc(tmp_path / "dem.asc", np.zeros((4, 4)), dx=10.0)
    _asc(tmp_path / "n.asc", np.full((4, 4), 0.08), dx=10.0, xll=10.0)      # one cell east
    _asc(tmp_path / "h.asc", np.zeros((4, 4)), dx=10.0)
    base = "demfile dem.asc\nz_units m\nxy_units m\nsim_time 10\n"
    (tmp_path / "a.par").write_text(base + "manningfile n.asc\n")
    (tmp_path / "b.par").write_text(base + "startfile h.asc\n")
    with pytest.raises(ValueError, match="roughness grid is not registered.*xllcorner 10"):
        load_par(tmp_path / "a.par")
    assert load_par(tmp_path / "b.par").h0.shape == (4, 4)


# --- #44: a missing saveint stays "no snapshots" after --sim-time ----------------------------

def test_par_saveint_default_survives_a_sim_time_override(tmp_path):
    """The .par default used to be sim_time + 10 frozen at load, so `--sim-time 86400` on a
    deck without saveint made 0 < saveint <= sim_time true and wrote thousands of .wd
    rasters; the .toml path did not. Both now mean "no snapshots" unless saveint is set."""
    from segais.cli import _apply_deck_overrides
    from segais.loaders import load_par, load_toml
    _asc(tmp_path / "dem.asc", np.zeros((4, 4)))
    (tmp_path / "run.par").write_text("demfile dem.asc\nz_units m\nxy_units m\nsim_time 3600\n")
    (tmp_path / "run.toml").write_text('[domain]\ndem = "dem.asc"\nz_units = "m"\n'
                                       'xy_units = "m"\n[time]\nsim_time = 3600\n')
    for d in (_apply_deck_overrides(load_par(tmp_path / "run.par"), {"sim_time": 86400.0}),
              load_toml(tmp_path / "run.toml", {"sim_time": 86400.0})):
        assert d.sim_time == 86400.0
        assert not (0.0 < d.saveint <= d.sim_time), d.saveint
    # an explicit saveint, in the deck or on the command line, is kept
    assert _apply_deck_overrides(load_par(tmp_path / "run.par"), {"saveint": 600.0}).saveint == 600.0
    (tmp_path / "s.par").write_text("demfile dem.asc\nz_units m\nxy_units m\nsim_time 3600\n"
                                    "saveint 900\n")
    assert load_par(tmp_path / "s.par").saveint == 900.0


def test_lengthened_par_run_writes_no_snapshots(tmp_path):
    par = _wet_par(tmp_path)                 # sim_time 20, no saveint
    assert main(["run", str(par), "--solver", "nit", "--backend", "numpy",
                 "--sim-time", "40"]) == 0
    out = tmp_path / "out"
    assert (out / "run.max").is_file()
    assert sorted(p.name for p in out.glob("run-*.wd")) == []
    # and asking for snapshots still works
    assert main(["run", str(par), "--solver", "nit", "--backend", "numpy",
                 "--sim-time", "40", "--saveint", "20"]) == 0
    assert sorted(p.name for p in out.glob("run-*.wd")) == ["run-0001.wd", "run-0002.wd"]


# --- #45: --roughness wins over a roughness_file on TOML decks, as it does on .par ---------

def test_roughness_override_replaces_a_toml_roughness_grid(tmp_path):
    """The override only changed the default that the grid then overwrote, so a TOML
    sensitivity run with --roughness 0.10 was identical to the baseline."""
    from segais.cli import _apply_deck_overrides
    from segais.loaders import load_par, load_toml
    _asc(tmp_path / "dem.asc", np.zeros((4, 4)))
    _asc(tmp_path / "n.asc", np.full((4, 4), 0.08))
    (tmp_path / "run.toml").write_text(
        '[domain]\ndem = "dem.asc"\nz_units = "m"\nxy_units = "m"\nroughness = 0.05\n'
        'roughness_file = "n.asc"\n[time]\nsim_time = 10\n')
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nz_units m\nxy_units m\nfpfric 0.05\nmanningfile n.asc\nsim_time 10\n")
    assert np.unique(load_toml(tmp_path / "run.toml").n).tolist() == [0.08]      # baseline
    toml_n = load_toml(tmp_path / "run.toml", {"roughness": 0.10}).n
    par_n = _apply_deck_overrides(load_par(tmp_path / "run.par"), {"roughness": 0.10}).n
    assert np.unique(toml_n).tolist() == [0.10]
    np.testing.assert_array_equal(toml_n, par_n)
    # other overrides leave the grid alone
    assert np.unique(load_toml(tmp_path / "run.toml", {"sim_time": 20.0}).n).tolist() == [0.08]
