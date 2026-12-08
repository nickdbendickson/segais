"""The .prj check reads the forms tools write: WKT2 bound CRSs, local and engineering CRSs,
Web Mercator, geoid-grid compounds and the old ArcInfo keyword .prj. The samples in prj/ are
PROJ 9.4 (projinfo) output, except the ArcInfo files and the two local CRSs, which are written
the way older tools write them."""
from pathlib import Path

import pytest

from segais.units_check import check_dem_units, prj_beside, vertical_problem, wkt_problem

PRJ = Path(__file__).parent / "prj"


def _read(name: str) -> str:
    return (PRJ / name).read_text()


@pytest.mark.parametrize("name,says", [
    ("bound_nd_north_ft.wkt2", "foot (0.3048 m)"),        # BOUNDCRS: the WGS 84 target is not the grid's
    ("local_ftus.gdal", "US survey foot"),
    ("engineering_ft.wkt2", "foot (0.3048 m)"),
    ("web_mercator.esri", "Mercator"),
    ("web_mercator.wkt2", "Mercator"),
    ("web_mercator_102100.gdal", "Mercator"),
    ("arcinfo_stateplane_ft.prj", "feet"),
    ("arcinfo_geographic.prj", "degrees"),
])
def test_horizontal_stop(name, says):
    assert says in wkt_problem(_read(name))


@pytest.mark.parametrize("name", ["bound_nd_north_m.wkt2", "local_m.gdal", "arcinfo_utm_m.prj",
                                  "utm_geoidgrid_m.wkt2", "bound_vertical_m.wkt2"])
def test_metre_forms_load(name, tmp_path):
    (tmp_path / "dem.asc").write_text("")
    (tmp_path / "dem.prj").write_text(_read(name))
    check_dem_units(tmp_path / "dem.asc")


def test_a_vertical_crs_bound_to_wgs84_is_not_degrees():
    # BOUNDCRS[SOURCECRS[VERTCRS ...]],TARGETCRS[GEOGCRS["WGS 84" ...]]: the geographic CRS is
    # the bound target, not the grid's system.
    assert wkt_problem(_read("bound_vertical_m.wkt2")) == ""
    assert wkt_problem(_read("bound_vertical_ftus.wkt2")) == ""
    assert "US survey foot" in vertical_problem(_read("bound_vertical_ftus.wkt2"))


def test_feet_heights_in_a_geoid_grid_compound_stop(tmp_path):
    (tmp_path / "dem.asc").write_text("")
    (tmp_path / "dem.prj").write_text(_read("utm_geoidgrid_ftus.wkt2"))
    assert wkt_problem(_read("utm_geoidgrid_ftus.wkt2")) == ""
    with pytest.raises(ValueError, match="vertical coordinate system"):
        check_dem_units(tmp_path / "dem.asc")


@pytest.mark.parametrize("zunits", ["FEET", "3.2808"])
def test_arcinfo_zunits_in_feet_stop_with_the_multiply_advice(tmp_path, zunits):
    # GDAL never reads Zunits, so the advice must not promise that gdalwarp converts them.
    prj = _read("arcinfo_utm_m_zfeet.prj").replace("Zunits        FEET", f"Zunits        {zunits}")
    assert wkt_problem(prj) == "" and vertical_problem(prj)
    (tmp_path / "dem.asc").write_text("")
    (tmp_path / "dem.prj").write_text(prj)
    with pytest.raises(ValueError) as e:
        check_dem_units(tmp_path / "dem.asc")
    msg = str(e.value)
    assert "GDAL does not read Zunits" in msg and "0.3048" in msg
    assert "converts" not in msg.replace("would not convert", "") and "-s_srs" not in msg


def test_arcinfo_zunits_with_feet_units_says_multiply_not_convert_again(tmp_path):
    prj = _read("arcinfo_stateplane_ft.prj").replace("Zunits        NO", "Zunits        FEET")
    (tmp_path / "dem.asc").write_text("")
    (tmp_path / "dem.asc.prj").write_text(prj)
    with pytest.raises(ValueError) as e:
        check_dem_units(tmp_path / "dem.asc")
    msg = str(e.value)
    assert "Do not convert them again" not in msg and "-s_srs" not in msg
    assert "GDAL does not" in msg and "rename dem.asc.prj" in msg


@pytest.mark.parametrize("text,says", [
    ("Projection    STATEPLANE\nUnits         3.2808\nParameters\n", "a unit of 0.304804 m"),
    ("Projection    GEOGRAPHIC\nDatum         NAD83\nParameters\n", "degrees"),
    ("Projection    MERCATOR\nDatum         WGS84\nParameters\n", "Mercator"),
])
def test_more_arcinfo_forms_stop(text, says):
    assert says in wkt_problem(text)


@pytest.mark.parametrize("text", ["Projection    UTM\nUnits         METERS\nZunits        1\n",
                                  "Projection    UTM\nUnits         1.0\nZunits        METERS\n",
                                  "", "not a prj at all\n", "\x00\x01binary"])
def test_metre_or_unreadable_arcinfo_text_loads(text):
    assert wkt_problem(text) == "" and vertical_problem(text) == ""


@pytest.mark.parametrize("method", ["Transverse_Mercator", "Transverse Mercator",
                                    "Hotine_Oblique_Mercator_Azimuth_Center",
                                    "Hotine Oblique Mercator (variant B)"])
def test_transverse_and_oblique_mercator_load(method):
    wkt = (f'PROJCS["x",GEOGCS["NAD83",UNIT["degree",0.0174532925199433]],'
           f'PROJECTION["{method}"],UNIT["metre",1]]')
    assert wkt_problem(wkt) == ""


def test_mercator_message_says_why(tmp_path):
    (tmp_path / "dem.asc").write_text("")
    (tmp_path / "dem.prj").write_text(_read("web_mercator.esri"))
    with pytest.raises(ValueError, match="ground metres only along its standard parallel"):
        check_dem_units(tmp_path / "dem.asc")


def test_upper_case_prj_is_found(tmp_path):
    (tmp_path / "DEM.ASC").write_text("")
    (tmp_path / "DEM.PRJ").write_text(_read("local_ftus.gdal"))
    assert prj_beside(tmp_path / "DEM.ASC") is not None
    with pytest.raises(ValueError, match="US survey foot"):
        check_dem_units(tmp_path / "DEM.ASC")
