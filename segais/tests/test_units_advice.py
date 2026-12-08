"""What the unit stops advise for the vertical datum, a byte-order mark, a local (site) system
and the ArcInfo Units words GDAL misreads. Each route was followed with GDAL 3.8 and PROJ 9.4,
with and without an NGVD29-to-NAVD88 grid or a geoid model on the PROJ path, and gave metres
once. The samples in prj/ are projinfo output, except sp_ellipsoidal_ftus.esri,
utm_ellipsoidal_ftus.esri (ArcGIS 9.3 ellipsoidal VERTCS), utm_navd88_ext.gdal (GDAL's
PROJ4_GRIDS extension) and local_m_navd88_ftus.gdal, which are written the way those tools
write them."""
from pathlib import Path

import pytest

from segais.units_check import check_dem_units, vertical_datum, vertical_problem, wkt_problem

PRJ = Path(__file__).parent / "prj"


def _read(name: str) -> str:
    return (PRJ / name).read_text()


def _stop(tmp_path, text, prj="dem.prj", grid="dem.asc", bom=False, **kw) -> str:
    (tmp_path / grid).write_text("")
    (tmp_path / prj).write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode())
    with pytest.raises(ValueError) as e:
        check_dem_units(tmp_path / grid, **kw)
    return str(e.value)


# -- the vertical datum ------------------------------------------------------------------------

@pytest.mark.parametrize("name,datum", [
    ("sp_ngvd29_ftus.esri", "NGVD29"), ("sp_ngvd29_ftus.wkt2", "NGVD29"),
    ("utm_ngvd29_ftus.gdal", "NGVD29"), ("utm_navd88_ftus.esri", "NAVD88"),
    ("local_m_navd88_ftus.gdal", "NAVD88"),
    # GDAL reaches these through the ellipsoid, so a target cannot simply keep them.
    ("sp_ellipsoidal_ftus.esri", ""), ("utm_ellipsoidal_ftus.esri", ""),
    ("utm_navd88_ext.gdal", ""), ("utm_geoidgrid_ftus.wkt2", ""),
    ("bound_vertical_ftus.wkt2", ""), ("bound_nd_north_ft.wkt2", ""), ("local_ftus.gdal", ""),
])
def test_vertical_datum(name, datum):
    assert vertical_datum(_read(name)) == datum


@pytest.mark.parametrize("name", ["sp_ngvd29_ftus.esri", "sp_ngvd29_ftus.wkt2"])
@pytest.mark.parametrize("what", ["DEM", "start grid"])
def test_ngvd29_heights_are_converted_on_ngvd29(tmp_path, name, what):
    # NGVD29 to NAVD88 would add the datum offset (to the depths of a start grid as well).
    msg = _stop(tmp_path, _read(name), what=what)
    assert "-t_srs EPSG:26914+7968 -ot Float32" in msg and "on NGVD29" in msg
    assert "Do not convert them again" in msg
    assert "5703" not in msg and "NAVD88" not in msg and "-novshift" not in msg


def test_ngvd29_metre_heights_keep_ngvd29(tmp_path):
    prj = _read("sp_ngvd29_ftus.esri").replace("VERTCS[\"NGVD_1929\"", "VERTCS[\"NGVD_1929_m\"")
    prj = prj.replace('UNIT["US survey foot",0.304800609601219]]', 'UNIT["Meter",1.0]]')
    msg = _stop(tmp_path, prj)
    assert "EPSG:26914+7968" in msg and "keep that datum" in msg and "NAVD88" not in msg


def test_other_datum_feet_heights_get_novshift_and_multiply(tmp_path):
    msg = _stop(tmp_path, _read("sp_ellipsoidal_ftus.esri"))
    assert "-t_srs EPSG:26914 -novshift -ot Float32" in msg
    assert "multiply them by 0.3048006 afterwards" in msg and "--type=Float32" in msg
    assert "+5703" not in msg and "Do not convert" not in msg


def test_other_datum_metre_heights_get_novshift(tmp_path):
    prj = _read("utm_navd88_ext.gdal").replace('UNIT["metre",1],AXIS["Easting"',
                                               'UNIT["foot",0.3048],AXIS["Easting"')
    msg = _stop(tmp_path, prj)
    assert "-novshift -ot Float32" in msg and "-novshift matters" in msg
    assert "+5703" not in msg and "multiply" not in msg


def test_a_roughness_grid_always_gets_novshift(tmp_path):
    msg = _stop(tmp_path, _read("sp_ngvd29_ftus.esri"), heights=False, what="roughness grid")
    assert "-t_srs EPSG:26914 -novshift" in msg and "7968" not in msg


def test_vertical_stop_on_ngvd29_targets_ngvd29_in_metres(tmp_path):
    msg = _stop(tmp_path, _read("utm_ngvd29_ftus.gdal"))
    assert "not both" in msg and "-t_srs EPSG:26914+7968" in msg
    assert "gdal_translate -a_srs EPSG:26914+7968" in msg and "5703" not in msg
    assert "--type=Float32" in msg


@pytest.mark.parametrize("name,why", [
    ("utm_ellipsoidal_ftus.esri", "not NAVD88 or NGVD29"),
    ("utm_geoidgrid_ftus.wkt2", "not NAVD88 or NGVD29"),
    ("bound_vertical_ftus.wkt2", "not NAVD88 or NGVD29"),
    ("local_m_navd88_ftus.gdal", "local (site)"),
])
def test_vertical_stop_without_a_target_says_multiply_only(tmp_path, name, why):
    msg = _stop(tmp_path, _read(name))
    assert why in msg and "Multiply the values by 0.3048006" in msg and "--type=Float32" in msg
    assert "gdalwarp" not in msg and "EPSG:26914" not in msg and "not both" not in msg


def test_vertical_stop_with_no_horizontal_system(tmp_path):
    prj = ('VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",'
           '2005],UNIT["US survey foot",0.304800609601219]]')
    msg = _stop(tmp_path, prj)
    assert "names no horizontal system" in msg and "gdalwarp -" not in msg


# -- a byte-order mark -------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["web_mercator.esri", "bound_nd_north_ft.wkt2",
                                  "sp_ngvd29_ftus.esri", "arcinfo_stateplane_ft.prj"])
def test_a_byte_order_mark_is_named(tmp_path, name):
    # GDAL refuses it with -s_srs and ignores it beside the grid: without a source CRS,
    # gdalwarp relabels feet as metres.
    msg = _stop(tmp_path, _read(name), bom=True)
    assert "starts with a byte-order mark" in msg and "save it again without one" in msg


def test_no_byte_order_mark_no_word(tmp_path):
    assert "byte-order" not in _stop(tmp_path, _read("sp_ngvd29_ftus.esri"))


def test_a_vertical_stop_names_the_byte_order_mark(tmp_path):
    assert "byte-order mark" in _stop(tmp_path, _read("utm_navd88_ftus.esri"), bom=True)


def test_arcinfo_after_a_byte_order_mark_is_read():
    assert "feet" in wkt_problem("﻿" + _read("arcinfo_stateplane_ft.prj"))
    assert vertical_problem("﻿" + _read("arcinfo_utm_m_zfeet.prj"))


@pytest.mark.parametrize("name", ["arcinfo_utm_m.prj", "bound_nd_north_m.wkt2"])
def test_a_metre_prj_with_a_byte_order_mark_loads(tmp_path, name):
    (tmp_path / "dem.asc").write_text("")
    (tmp_path / "dem.prj").write_bytes(b"\xef\xbb\xbf" + _read(name).encode())
    check_dem_units(tmp_path / "dem.asc")


# -- a local (site) system ---------------------------------------------------------------------

@pytest.mark.parametrize("name,factor", [("local_ftus.gdal", "0.3048006096"),
                                         ("engineering_ft.wkt2", "0.3048")])
def test_a_local_system_in_feet_is_rescaled_not_reprojected(tmp_path, name, factor):
    # PROJ has no operation from a site system to UTM: gdalwarp would fail.
    msg = _stop(tmp_path, _read(name))
    assert "gdalwarp cannot reproject it" in msg and "rescale the DEM" in msg
    assert f"xllcorner, yllcorner and cellsize in its header by {factor} (" in msg
    assert "If its heights are in feet too" in msg and "--type=Float32" in msg
    assert "-t_srs" not in msg and "EPSG" not in msg


def test_a_local_roughness_grid_is_rescaled_without_a_heights_note(tmp_path):
    msg = _stop(tmp_path, _read("local_ftus.gdal"), heights=False, what="roughness grid")
    assert "rescale the roughness grid" in msg and "heights" not in msg.split("rescale")[1]


def test_a_local_system_with_feet_heights_scales_both(tmp_path):
    prj = _read("local_m_navd88_ftus.gdal").replace('UNIT["metre",1]', 'UNIT["foot",0.3048]')
    msg = _stop(tmp_path, prj)
    assert "header by 0.3048 (" in msg and "multiply them by 0.3048006 too" in msg


# -- ArcInfo Units and names ---------------------------------------------------------------------

@pytest.mark.parametrize("word", ["FT", "FOOT", "ft", "Foot"])
def test_arcinfo_units_gdal_reads_as_metres_must_be_changed(tmp_path, word):
    # GDAL's ArcInfo reader takes FEET, METERS or a number; FT and FOOT come back as metres.
    msg = _stop(tmp_path, _read("arcinfo_stateplane_ft.prj").replace("FEET", word))
    assert f"GDAL reads 'Units {word}' as metres: change it to 'Units FEET' first" in msg


@pytest.mark.parametrize("units", ["FEET", "3.2808"])
def test_arcinfo_units_gdal_reads_get_no_note(tmp_path, units):
    msg = _stop(tmp_path, _read("arcinfo_stateplane_ft.prj").replace("FEET", units))
    assert "change it to" not in msg and "rename" not in msg


def test_arcinfo_upper_case_name_beside_its_grid_is_not_renamed(tmp_path):
    msg = _stop(tmp_path, _read("arcinfo_stateplane_ft.prj"), prj="DEM.PRJ", grid="DEM.ASC")
    assert "rename" not in msg


def test_arcinfo_zunits_meters_adds_nothing_about_heights(tmp_path):
    prj = _read("arcinfo_stateplane_ft.prj").replace("Zunits        NO", "Zunits        METERS")
    msg = _stop(tmp_path, prj)
    assert "records no vertical CRS" not in msg and "multiply" not in msg


@pytest.mark.parametrize("units", ["DD", "DMS", "RADIANS", "SECONDS"])
def test_arcinfo_angle_units_under_a_projection_are_degrees(units):
    assert "degrees" in wkt_problem(f"Projection    UTM\nZone 14\nUnits         {units}\n")


# -- floating point ------------------------------------------------------------------------------

@pytest.mark.parametrize("name,replace", [
    ("bound_nd_north_ft.wkt2", None),                     # no vertical CRS: multiply if feet
    ("arcinfo_utm_m_zfeet.prj", None),                    # ArcInfo Zunits: vertical stop
    ("arcinfo_stateplane_ft.prj", ("Zunits        NO", "Zunits        FEET")),
    ("utm_navd88_ftus.esri", None),                       # NAVD88: the multiply way
])
def test_every_multiply_route_says_floating_point(tmp_path, name, replace):
    # gdal_calc.py keeps an integer grid's type: whole feet would become whole metres.
    text = _read(name)
    if replace:
        text = text.replace(*replace)
    msg = _stop(tmp_path, text)
    assert "multiply" in msg.lower() and "floating point" in msg and "--type=Float32" in msg


# -- Plate Carree, quoting, the declaration ------------------------------------------------------

@pytest.mark.parametrize("name", ["plate_carree.esri", "equidistant_cylindrical.wkt2",
                                  "equirectangular.gdal"])
def test_plate_carree_stops(tmp_path, name):
    # East-west grid metres are ground metres only along the standard parallel, as in Mercator.
    assert "Plate Carree" in wkt_problem(_read(name))
    msg = _stop(tmp_path, _read(name))
    assert "only along its standard parallel" in msg and "-t_srs EPSG:26914" in msg


def test_equidistant_conic_is_not_plate_carree():
    wkt = ('PROJCS["x",GEOGCS["NAD83",UNIT["degree",0.0174532925199433]],'
           'PROJECTION["Equidistant_Conic"],UNIT["metre",1]]')
    assert wkt_problem(wkt) == ""


def test_a_prj_name_with_a_space_is_quoted(tmp_path):
    msg = _stop(tmp_path, _read("sp_ngvd29_ftus.esri"), prj="my dem.prj", grid="my dem.asc")
    assert 'gdalwarp -s_srs "my dem.prj" -t_srs' in msg


def test_the_declaration_message_says_a_converted_grid_needs_only_the_declaration():
    from segais.loaders.par import resolve_units
    for decl in ({"z_decl": "ft", "xy_decl": "m"}, {"z_decl": "m", "xy_decl": "ft"}):
        with pytest.raises(ValueError, match="already in metres, only change the declaration"):
            resolve_units(**decl)
