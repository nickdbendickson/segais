"""The .prj check covers every grid a deck reads, not only the DEM, and the declared-unit
messages give the right fix for each axis in each deck format."""
from pathlib import Path

import numpy as np
import pytest

from segais.loaders.par import load_par
from segais.loaders.toml import load_toml

GEOG = ('GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,'
        '298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')
UTM_M = ('PROJCS["NAD83 / UTM zone 14N",' + GEOG + ',PROJECTION["Transverse_Mercator"],'
         'PARAMETER["false_easting",500000],UNIT["metre",1],AXIS["Easting",EAST]]')
ND_FT = ('PROJCS["NAD83 / North Dakota North (ft)",' + GEOG + ',PROJECTION['
         '"Lambert_Conformal_Conic_2SP"],PARAMETER["false_easting",1968503.937],'
         'UNIT["foot",0.3048],AXIS["Easting",EAST]]')
UTM_M_HEIGHT_FT = ('COMPD_CS["UTM 14N + NAVD88 height (ftUS)",' + UTM_M + ',VERT_CS["NAVD88 '
                   'height (ftUS)",VERT_DATUM["NAVD88",2005],UNIT["US survey foot",'
                   '0.3048006096012192]]]')


def _asc(path: Path, ny: int, nx: int, dx: float, value: float):
    with open(path, "w") as f:
        f.write(f"ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize {dx}\n"
                "NODATA_value -9999\n")
        np.savetxt(f, np.full((ny, nx), value), fmt="%.3f")


def _toml_case(td: Path, extra: str):
    _asc(td / "dem.asc", 2, 2, 30.0, 100.0)
    _asc(td / "fine.asc", 4, 4, 15.0, 100.0)
    _asc(td / "n.asc", 2, 2, 30.0, 0.05)
    _asc(td / "start.asc", 2, 2, 30.0, 0.0)
    (td / "run.toml").write_text('[domain]\ndem = "dem.asc"\nz_units = "metres"\n'
                                 'xy_units = "metres"\n' + extra + '[time]\nsim_time = 10\n')
    return td / "run.toml"


def _par_case(td: Path, extra: str):
    _asc(td / "dem.asc", 2, 2, 30.0, 100.0)
    _asc(td / "n.asc", 2, 2, 30.0, 0.05)
    _asc(td / "start.asc", 2, 2, 30.0, 0.0)
    (td / "run.par").write_text("demfile dem.asc\nsim_time 10\nz_units metres\n"
                                "xy_units metres\n" + extra)
    return td / "run.par"


@pytest.mark.parametrize("key,grid,what", [("dem_fine", "fine.asc", "fine DEM"),
                                           ("roughness_file", "n.asc", "roughness grid"),
                                           ("start", "start.asc", "start grid")])
def test_toml_feet_prj_beside_any_grid_stops(tmp_path, key, grid, what):
    extra = f'{key} = "{grid}"\n' + ("r = 2\n" if key == "dem_fine" else "")
    toml = _toml_case(tmp_path, extra)
    load_toml(toml)                                     # loads without a .prj
    (tmp_path / grid.replace(".asc", ".prj")).write_text(ND_FT)
    with pytest.raises(ValueError) as e:
        load_toml(toml)
    assert grid in str(e.value) and f"Reproject the {what}" in str(e.value)


@pytest.mark.parametrize("key,grid", [("manningfile", "n.asc"), ("startfile", "start.asc")])
def test_par_feet_prj_beside_any_grid_stops(tmp_path, key, grid):
    par = _par_case(tmp_path, f"{key} {grid}\n")
    load_par(par)
    (tmp_path / (grid + ".prj")).write_text(ND_FT)
    with pytest.raises(ValueError, match="Segais computes in metres"):
        load_par(par)


@pytest.mark.parametrize("key,grid", [("dem_fine", "fine.asc"), ("start", "start.asc")])
def test_feet_heights_beside_a_height_grid_stop(tmp_path, key, grid):
    extra = f'{key} = "{grid}"\n' + ("r = 2\n" if key == "dem_fine" else "")
    toml = _toml_case(tmp_path, extra)
    (tmp_path / grid.replace(".asc", ".prj")).write_text(UTM_M_HEIGHT_FT)
    with pytest.raises(ValueError) as e:
        load_toml(toml)
    assert "vertical coordinate system" in str(e.value) and "0.3048" in str(e.value)


def test_par_feet_heights_beside_the_start_grid_stop(tmp_path):
    par = _par_case(tmp_path, "startfile start.asc\n")
    (tmp_path / "start.prj").write_text(UTM_M_HEIGHT_FT)
    with pytest.raises(ValueError, match="start grid's values are read as metres"):
        load_par(par)


@pytest.mark.parametrize("deck", ["toml", "par"])
def test_roughness_grid_ignores_a_vertical_crs(tmp_path, deck):
    # Manning's n is not a height: a copied DEM .prj with feet heights does not stop it.
    if deck == "toml":
        path, load = _toml_case(tmp_path, 'roughness_file = "n.asc"\n'), load_toml
    else:
        path, load = _par_case(tmp_path, "manningfile n.asc\n"), load_par
    _asc(tmp_path / "n.asc", 2, 2, 30.0, 0.073)           # not the default, so it was read
    (tmp_path / "n.prj").write_text(UTM_M_HEIGHT_FT)
    assert load(path).n[0, 0] == pytest.approx(0.073)


def test_vertical_stop_gives_two_ways_and_warns_against_both(tmp_path):
    toml = _toml_case(tmp_path, "")
    (tmp_path / "dem.prj").write_text(UTM_M_HEIGHT_FT)
    with pytest.raises(ValueError) as e:
        load_toml(toml)
    msg = str(e.value)
    assert "not both" in msg and "EPSG:26914+5703" in msg and "GDAL 3.4" in msg
    assert "0.3048006" in msg and "gdal_translate -a_srs" in msg
    assert "-s_srs dem.prj" in msg and "-ot Float32" in msg
    assert "does not rescale" not in msg


def test_a_dem_asc_prj_is_named_in_the_advice(tmp_path):
    # GDAL does not read dem.asc.prj by itself: the command must hand it over.
    toml = _toml_case(tmp_path, "")
    (tmp_path / "dem.asc.prj").write_text(UTM_M_HEIGHT_FT)
    with pytest.raises(ValueError, match=r"-s_srs dem\.asc\.prj"):
        load_toml(toml)


ND_FT_HEIGHT_FT = ('COMPD_CS["ND North ft + NAVD88 height (ftUS)",' + ND_FT + ',VERT_CS["NAVD88 '
                   'height (ftUS)",VERT_DATUM["NAVD88",2005],UNIT["US survey foot",'
                   '0.3048006096012192]]]')
ND_FT_HEIGHT_M = ('COMPD_CS["ND North ft + NAVD88 height",' + ND_FT + ',VERT_CS["NAVD88 '
                  'height",VERT_DATUM["NAVD88",2005],UNIT["metre",1]]]')


@pytest.mark.parametrize("prj,says,not_says", [
    # The .prj records feet heights: GDAL converts them while reprojecting; don't do it twice.
    (ND_FT_HEIGHT_FT, ["EPSG:26914+5703", "Do not convert them again"], ["records no vertical"]),
    # No vertical CRS: reprojecting leaves the heights alone, so feet must be scaled too.
    (ND_FT, ["records no vertical CRS", "0.3048"], ["Do not convert"]),
    # Metre heights on NAVD88: keep the datum in the target, or GDAL may make them
    # ellipsoidal heights.
    (ND_FT_HEIGHT_M, ["EPSG:26914+5703", "ellipsoidal"],
     ["records no vertical", "Do not convert", "-novshift"]),
])
def test_horizontal_stop_says_what_reprojecting_does_to_the_heights(tmp_path, prj, says,
                                                                    not_says):
    toml = _toml_case(tmp_path, "")
    (tmp_path / "dem.prj").write_text(prj)
    with pytest.raises(ValueError) as e:
        load_toml(toml)
    msg = str(e.value)
    assert "Reproject the DEM" in msg and "-s_srs dem.prj" in msg and "-ot Float32" in msg
    for s in says:
        assert s in msg
    for s in not_says:
        assert s not in msg


@pytest.mark.parametrize("prj,novshift", [(ND_FT_HEIGHT_FT, True), (ND_FT_HEIGHT_M, True),
                                          (ND_FT, False)])
def test_roughness_horizontal_stop_warns_about_vertical_shift(tmp_path, prj, novshift):
    toml = _toml_case(tmp_path, 'roughness_file = "n.asc"\n')
    (tmp_path / "n.prj").write_text(prj)
    with pytest.raises(ValueError) as e:
        load_toml(toml)
    msg = str(e.value)
    assert "Reproject the roughness grid" in msg
    assert ("-novshift" in msg) is novshift
    assert "0.3048 (US survey" not in msg and "Do not convert" not in msg


def test_z_feet_message_gives_one_way_only(tmp_path):
    par = _par_case(tmp_path, "")
    par.write_text(par.read_text().replace("z_units metres", "z_units feet"))
    with pytest.raises(ValueError) as e:
        load_par(par)
    msg = str(e.value)
    assert "0.3048" in msg and "one way only" in msg and "EPSG:26914+5703" in msg
    assert "-s_srs" in msg and "-ot Float32" in msg and "--type=Float32" in msg
    assert "EPSG:26914+7968" in msg
    assert "does not rescale" not in msg and "'z_units metres'" in msg


def test_xy_feet_message_says_reproject_in_toml_syntax(tmp_path):
    toml = _toml_case(tmp_path, "")
    toml.write_text(toml.read_text().replace('xy_units = "metres"', 'xy_units = "ft"'))
    with pytest.raises(ValueError) as e:
        load_toml(toml)
    msg = str(e.value)
    assert "Reproject the grid" in msg and 'xy_units = "metres" in the [domain] table' in msg
    assert "-s_srs" in msg and "EPSG:26914+5703" in msg and "ellipsoidal" in msg
    assert "-novshift" in msg and "its CRS code if it has none" in msg and "relabels" in msg
    assert "'xy_units metres'" not in msg


def test_unknown_unit_message_uses_the_deck_syntax(tmp_path):
    toml = _toml_case(tmp_path, "")
    toml.write_text(toml.read_text().replace('z_units = "metres"', 'z_units = "cubits"'))
    with pytest.raises(ValueError, match=r'unrecognised.*z_units = "metres" in the \[domain\]'):
        load_toml(toml)


def test_condition_gives_its_grids_the_fine_dems_prj(tmp_path, capsys):
    # A deck that later loads the conditioned fine DEM is still unit-checked.
    from segais.cli import main
    from segais.grid.example import build
    deck = build(tmp_path, culvert=False, sim_time=60.0)
    (tmp_path / "fine.prj").write_text(UTM_M)
    assert main(["condition", str(deck)]) == 0
    fine = tmp_path / "out" / "example.fine.asc"
    assert fine.with_suffix(".prj").read_text() == UTM_M
    assert (tmp_path / "out" / "example.delta.prj").read_text() == UTM_M


def test_condition_without_a_prj_writes_none(tmp_path, capsys):
    from segais.cli import main
    from segais.grid.example import build
    deck = build(tmp_path, culvert=False, sim_time=60.0)
    assert main(["condition", str(deck)]) == 0
    assert not list((tmp_path / "out").glob("*.prj"))


def test_the_generated_example_declares_metres(tmp_path):
    import warnings
    from segais.grid.example import build
    deck = build(tmp_path, culvert=False, sim_time=60.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = load_toml(deck)
    assert d.z_units == "metres (declared)" and d.xy_units == "metres (declared)"


def test_condition_twice_on_its_own_output(tmp_path, capsys):
    # The example says to point dem_fine at the conditioned grid; conditioning again must not
    # trip over copying its .prj onto itself.
    from segais.cli import main
    from segais.grid.example import build
    deck = build(tmp_path, culvert=False, sim_time=60.0)
    (tmp_path / "fine.prj").write_text(UTM_M)
    assert main(["condition", str(deck)]) == 0
    deck.write_text(deck.read_text().replace('dem_fine = "fine.asc"',
                                             'dem_fine = "out/example.fine.asc"'))
    assert main(["condition", str(deck)]) == 0
    assert (tmp_path / "out" / "example.fine.prj").read_text() == UTM_M
