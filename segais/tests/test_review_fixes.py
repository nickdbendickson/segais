"""Fixes from the 2026-12-12 code review: source units, grid headers, deck switches,
hydrograph checks, the shared CFL rule and output-path confinement."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from segais.cli import main
from segais.core import simulate
from segais.core.params import CFL_MAX, resolve_cfl
from segais.deck import check_output_names, parse_flag
from segais.loaders import load_par, load_toml
from segais.loaders.par import _read_asc, _read_bdy

from _core_util import BACKENDS, const_series, deck


def _asc(path, a, dx=10.0, corner="xllcorner 0\nyllcorner 0\n", nodata="NODATA_value -9999\n"):
    a = np.asarray(a, float)
    with open(path, "w") as f:
        f.write(f"ncols {a.shape[1]}\nnrows {a.shape[0]}\n{corner}cellsize {dx}\n{nodata}")
        np.savetxt(f, a, fmt="%.4f")


def _par(tmp_path, extra="", dem=None):
    _asc(tmp_path / "dem.asc", np.zeros((4, 4)) if dem is None else dem)
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nz_units m\nxy_units m\nsim_time 10\ninitial_tstep 1\n" + extra)
    return tmp_path / "run.par"


# --- 1. point sources are m2/s per unit width ---------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
def test_point_source_adds_q_dt_dx(backend):
    q, dx, t = 2.0, 10.0, 10.0
    d = deck(np.zeros((3, 3)), dx=dx, sim_time=t, dt_max=1.0,
             sources=[(1, 1, const_series(q))])
    res = simulate(d, "acc", backend=backend)
    assert res.stats["vol_in_m3"] == pytest.approx(q * t * dx)
    assert res.stats["final_volume_m3"] == pytest.approx(q * t * dx)
    assert abs(res.stats["mass_error_m3"]) < 1e-9


def test_series_holds_end_values(tmp_path):
    (tmp_path / "f.bdy").write_text("c\nin\n2 seconds\n1.0 10\n3.0 20\n")
    s = _read_bdy(tmp_path / "f.bdy")["in"]
    assert np.interp([0.0, 15.0, 99.0], s.times, s.values).tolist() == [1.0, 2.0, 3.0]


# --- 2. xllcenter / yllcenter ---------------------------------------------------------------

def test_center_coordinates_move_half_a_cell(tmp_path):
    _asc(tmp_path / "c.asc", np.zeros((3, 3)), corner="xllcenter 5\nyllcenter 15\n")
    _, xll, yll, dx, _ = _read_asc(tmp_path / "c.asc")
    assert (xll, yll, dx) == (0.0, 10.0, 10.0)


def test_center_grid_puts_a_source_in_the_right_cell(tmp_path):
    _asc(tmp_path / "dem.asc", np.zeros((3, 3)), corner="xllcenter 5\nyllcenter 5\n")
    (tmp_path / "in.bci").write_text("P 14.0 5.0 QVAR s\n")
    (tmp_path / "in.bdy").write_text("c\ns\n1 seconds\n1.0 0\n")
    (tmp_path / "run.par").write_text(
        "demfile dem.asc\nz_units m\nxy_units m\nbcifile in.bci\nbdyfile in.bdy\n")
    d = load_par(tmp_path / "run.par")
    assert (d.xll, d.yll) == (0.0, 0.0)
    assert [(j, i) for j, i, _ in d.sources] == [(2, 1)]


# --- 3. deck switches -----------------------------------------------------------------------

@pytest.mark.parametrize("line,expected", [
    ("physicalinflow", True), ("physicalinflow 1", True), ("physicalinflow yes", True),
    ("physicalinflow 0", False), ("physicalinflow 0.0", False),
    ("physicalinflow false", False), ("physicalinflow off", False), ("", False)])
def test_par_physicalinflow_switch(tmp_path, line, expected):
    assert load_par(_par(tmp_path, line + "\n")).physicalinflow is expected


@pytest.mark.parametrize("line,fric2d", [("", True), ("1dfriction", False),
                                         ("1dfriction 1", False), ("1dfriction 0", True)])
def test_par_1dfriction_switch(tmp_path, line, fric2d):
    assert load_par(_par(tmp_path, line + "\n")).fric2d is fric2d


def test_par_switch_rejects_nonsense(tmp_path):
    with pytest.raises(ValueError, match="physicalinflow"):
        load_par(_par(tmp_path, "physicalinflow maybe\n"))


def test_toml_switches_accept_strings(tmp_path):
    _asc(tmp_path / "dem.asc", np.zeros((3, 3)))
    (tmp_path / "d.toml").write_text(
        '[domain]\ndem = "dem.asc"\nz_units = "m"\nxy_units = "m"\nfriction_1d = "false"\n'
        '[sources]\nphysicalinflow = "0"\n')
    d = load_toml(tmp_path / "d.toml")
    assert d.physicalinflow is False and d.fric2d is True


def test_parse_flag():
    assert parse_flag(True, "x") and not parse_flag(False, "x")
    assert parse_flag("TRUE", "x") and not parse_flag("No", "x")
    with pytest.raises(ValueError):
        parse_flag(["a", "b"], "x")


# --- 5. grid headers ------------------------------------------------------------------------

def test_grid_whose_header_disagrees_with_its_rows_is_refused(tmp_path):
    (tmp_path / "g.asc").write_text(
        "ncols 2\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999\n"
        "1 2 3\n4 5 6\n")
    with pytest.raises(ValueError, match="3 rows of 2 values but the data holds 2 rows of 3"):
        _read_asc(tmp_path / "g.asc")


def test_grid_header_defaults_and_requirements(tmp_path):
    _asc(tmp_path / "ok.asc", np.arange(6.0).reshape(2, 3), nodata="")
    z, *_rest, nodata = _read_asc(tmp_path / "ok.asc")
    assert z.shape == (2, 3) and nodata == -9999.0
    for name, text, msg in [
        ("a", "ncols 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2\n", "nrows"),
        ("b", "ncols 2\nnrows 1\nyllcorner 0\ncellsize 1\n1 2\n", "xllcorner"),
        ("c", "ncols 2\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 0\n1 2\n", "cellsize"),
        ("d", "ncols 2.5\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2\n", "integers"),
        ("e", "ncols 2\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 1\nbogus 3\n1 2\n", "bogus"),
    ]:
        (tmp_path / f"{name}.asc").write_text(text)
        with pytest.raises(ValueError, match=msg):
            _read_asc(tmp_path / f"{name}.asc")


def test_single_row_and_single_column_grids_still_load(tmp_path):
    _asc(tmp_path / "r.asc", np.array([[1.0, 2.0, 3.0]]))
    _asc(tmp_path / "c.asc", np.array([[1.0], [2.0], [3.0]]))
    assert _read_asc(tmp_path / "r.asc")[0].shape == (1, 3)
    assert _read_asc(tmp_path / "c.asc")[0].shape == (3, 1)


# --- 6. hydrographs -------------------------------------------------------------------------

@pytest.mark.parametrize("body,msg", [
    ("in\n0 seconds\n", "at least one"),
    ("in\n3 seconds\n1.0 0\n2.0 10\n", "declares 3 points but the file ends after 2"),
    ("in\n3 seconds\n1.0 0\n2.0 100\n3.0 50\n", "goes backwards"),
    ("in\n2 seconds\n1.0 0\nabc 10\n", "not numeric"),
    ("in\n2 seconds\n1.0 0\n2.0\n", "not '<value> <time>'"),
    ("in\n2 seconds\n1.0 0\nnan 10\n", "not finite"),
    ("in\nmany seconds\n1.0 0\n", "not '<n> <units>'"),
    ("in\ninf seconds\n1.0 0\n", "at least one"),
    ("in\nnan seconds\n1.0 0\n", "at least one"),
    ("in\n1.5 seconds\n1.0 0\n", "at least one"),
])
def test_bad_hydrograph_is_refused(tmp_path, body, msg):
    (tmp_path / "x.bdy").write_text("comment\n" + body)
    with pytest.raises(ValueError, match=msg):
        _read_bdy(tmp_path / "x.bdy")


def test_good_hydrograph_with_units_and_two_series(tmp_path):
    (tmp_path / "x.bdy").write_text(
        "c\na\n2 minutes\n1.0 0\n2.0 1\n\nb\n2 seconds\n5.0 0\n5.0 0\n")
    s = _read_bdy(tmp_path / "x.bdy")
    assert s["a"].times.tolist() == [0.0, 60.0] and s["b"].values.tolist() == [5.0, 5.0]


# --- 7. one CFL rule ------------------------------------------------------------------------

def test_resolve_cfl():
    assert resolve_cfl(0.4) == 0.4
    with pytest.warns(UserWarning, match="stability limit"):
        assert resolve_cfl(3.0) == CFL_MAX
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cfl"):
            resolve_cfl(bad)


def test_core_and_nit_apply_the_same_cfl_rule(tmp_path):
    with pytest.raises(ValueError, match="cfl"):
        simulate(deck(np.zeros((3, 3)), cfl=0.0), "acc", backend="numpy")
    ex = Path(__file__).resolve().parents[1] / "examples"
    for name in ("coarse.asc", "fine.asc", "start.asc", "nit_fine_dem.toml"):
        (tmp_path / name).write_bytes((ex / name).read_bytes())
    with pytest.raises(ValueError, match="cfl"):
        main(["run", str(tmp_path / "nit_fine_dem.toml"), "--solver", "nit", "--cfl", "0",
              "--backend", "numpy"])
    with pytest.warns(UserWarning, match="stability limit"):
        assert main(["run", str(tmp_path / "nit_fine_dem.toml"), "--solver", "nit",
                     "--cfl", "5", "--backend", "numpy"]) == 0


# --- 8. output paths ------------------------------------------------------------------------

@pytest.mark.parametrize("dirroot,resroot", [
    ("results", "run"), ("a/b", "run.v2"), ("./out", "r-1"), ("a\\b", "x")])
def test_ordinary_output_names_pass(dirroot, resroot):
    check_output_names(dirroot, resroot)


@pytest.mark.parametrize("dirroot,resroot", [
    ("/tmp/x", "run"), ("C:/x", "run"), ("C:\\x", "run"), ("..", "run"), ("a/../../b", "run"),
    ("results", "../escape"), ("results", "a/b"), ("results", "a\\b"), ("results", ".."),
    ("results", ""), ("", "run"), ("out/../out2", "x"),
    ("results", "C:out"), ("results", "run name"), ("results", "..."), ("results", "a:b"),
    ("C:out", "run"), ("a/.. /b", "run"), ("a/.. ./b", "run"), ("..", "run"), (". .", "run"),
    ("//server/share", "run")])
def test_escaping_output_names_are_refused(dirroot, resroot):
    with pytest.raises(ValueError):
        check_output_names(dirroot, resroot)


def test_loaders_refuse_escaping_output(tmp_path):
    with pytest.raises(ValueError, match="dirroot"):
        load_par(_par(tmp_path, f"dirroot {tmp_path / 'abs'}\n"))
    with pytest.raises(ValueError, match="resroot"):
        load_par(_par(tmp_path, "resroot ../../x\n"))
    (tmp_path / "d.toml").write_text(
        '[domain]\ndem = "dem.asc"\nz_units = "m"\nxy_units = "m"\n'
        '[output]\ndirroot = "../up"\n')
    with pytest.raises(ValueError, match="dirroot"):
        load_toml(tmp_path / "d.toml")


def test_out_dir_option_writes_elsewhere(tmp_path):
    deck_dir = tmp_path / "deck"
    deck_dir.mkdir()
    z = np.tile(np.linspace(1.0, 0.0, 6), (4, 1))
    h = np.zeros_like(z)
    h[:, :2] = 0.5
    _asc(deck_dir / "dem.asc", z)
    _asc(deck_dir / "start.asc", h)
    (deck_dir / "run.par").write_text(
        "demfile dem.asc\nstartfile start.asc\nz_units m\nxy_units m\nsim_time 20\n"
        "initial_tstep 1\nresroot case\n")
    elsewhere = tmp_path / "elsewhere"
    assert main(["run", str(deck_dir / "run.par"), "--backend", "numpy",
                 "--out-dir", str(elsewhere)]) == 0
    assert json.loads((elsewhere / "case.stats.json").read_text())["solver"] == "acc"
    assert not (deck_dir / "results").exists()


def test_no_warning_noise_for_a_normal_cfl():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulate(deck(np.zeros((3, 3)), sim_time=1.0, cfl=0.5), "acc", backend="numpy")
