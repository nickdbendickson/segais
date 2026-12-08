"""Both DEM-unit checks run in each loader: the .prj beside the DEM
(units_check.check_dem_units) and the deck's declared z_units/xy_units
(loaders.par.resolve_units). Neither can be used to talk the other out of a stop."""
import warnings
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


def _case(td: Path, prj: str, z: str, xy: str):
    with open(td / "dem.asc", "w") as f:
        f.write("ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 30.0\nNODATA_value -9999\n")
        np.savetxt(f, np.array([[100.0, 100.5], [99.5, 100.0]]), fmt="%.3f")
    (td / "dem.prj").write_text(prj)
    (td / "run.par").write_text(f"demfile dem.asc\nsim_time 3600\nz_units {z}\nxy_units {xy}\n")
    (td / "run.toml").write_text(f'[domain]\ndem = "dem.asc"\nz_units = "{z}"\nxy_units = "{xy}"\n'
                                 '[time]\nsim_time = 3600\n')
    return ((load_par, td / "run.par"), (load_toml, td / "run.toml"))


def test_metre_prj_does_not_excuse_a_feet_declaration(tmp_path):
    for load, path in _case(tmp_path, UTM_M, "feet", "metres"):
        with pytest.raises(ValueError, match="z_units 'feet' is feet"):
            load(path)


def test_metres_declaration_does_not_excuse_a_feet_prj(tmp_path):
    for load, path in _case(tmp_path, ND_FT, "metres", "metres"):
        with pytest.raises(ValueError) as e:
            load(path)
        assert "foot" in str(e.value) and "Segais computes in metres" in str(e.value)


def test_metre_prj_and_metres_declared_load_quietly(tmp_path):
    for load, path in _case(tmp_path, UTM_M, "metres", "metres"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # no "units were not declared" warning
            deck = load(path)
        assert deck.dx == 30.0
        assert deck.z_units == deck.xy_units == "metres (declared)"
