"""A grid in feet or degrees stops the load; a metre grid or one with no .prj loads."""
from pathlib import Path

import numpy as np
import pytest

from segais.loaders.par import load_par
from segais.loaders.toml import load_toml
from segais.units_check import wkt_problem

GEOG = ('GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,'
        '298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')
ND_FT = ('PROJCS["NAD83 / North Dakota North (ft)",' + GEOG + ',PROJECTION['
         '"Lambert_Conformal_Conic_2SP"],PARAMETER["false_easting",1968503.937],'
         'UNIT["foot",0.3048],AXIS["Easting",EAST]]')
UTM_M = ('PROJCS["NAD83 / UTM zone 14N",' + GEOG + ',PROJECTION["Transverse_Mercator"],'
         'PARAMETER["false_easting",500000],UNIT["metre",1],AXIS["Easting",EAST]]')
COMPOUND = ('COMPD_CS["UTM 14N + NAVD88 height (ftUS)",' + UTM_M + ',VERT_CS["NAVD88 height '
            '(ftUS)",VERT_DATUM["NAVD88",2005],UNIT["US survey foot",0.3048006096012192]]]')
WKT2_FT = ('PROJCRS["x",BASEGEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",6378137,298.257,'
           'LENGTHUNIT["metre",1]]]],CONVERSION["c",METHOD["Transverse Mercator"]],'
           'CS[Cartesian,2],AXIS["(X)",east],AXIS["(Y)",north],'
           'LENGTHUNIT["US survey foot",0.304800609601219]]')


def test_wkt_problem():
    assert wkt_problem(UTM_M) == ""
    assert wkt_problem(COMPOUND) == ""
    assert wkt_problem("") == "" and wkt_problem("not wkt") == ""
    assert "foot (0.3048 m)" in wkt_problem(ND_FT)
    assert "US survey foot" in wkt_problem(WKT2_FT)
    assert "degrees" in wkt_problem(GEOG)


def _case(td: Path, prj: str | None, prj_name: str = "dem.prj"):
    dem = np.array([[100.0, 100.5], [99.5, 100.0]])
    with open(td / "dem.asc", "w") as f:
        f.write("ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 30.0\nNODATA_value -9999\n")
        np.savetxt(f, dem, fmt="%.3f")
    if prj is not None:
        (td / prj_name).write_text(prj)
    (td / "run.par").write_text("demfile dem.asc\nsim_time 3600\n")
    (td / "run.toml").write_text('[domain]\ndem = "dem.asc"\n[time]\nsim_time = 3600\n')
    return td / "run.par", td / "run.toml"


@pytest.mark.parametrize("prj,name,word", [(ND_FT, "dem.prj", "foot"),
                                           (GEOG, "dem.asc.prj", "degrees"),
                                           (WKT2_FT, "dem.prj", "US survey foot")])
def test_feet_or_degrees_stop_both_loaders(tmp_path, prj, name, word):
    par, toml = _case(tmp_path, prj, name)
    for load, path in ((load_par, par), (load_toml, toml)):
        with pytest.raises(ValueError) as e:
            load(path)
        assert word in str(e.value) and "Segais computes in metres" in str(e.value)


@pytest.mark.parametrize("prj", [None, UTM_M, COMPOUND])
def test_metres_or_no_prj_load(tmp_path, prj):
    par, toml = _case(tmp_path, prj)
    assert load_par(par).dx == 30.0
    assert load_toml(toml).dx == 30.0
