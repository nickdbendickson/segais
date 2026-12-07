"""Stop on a grid that is not in metres.

Segais computes in SI: a DEM's cell size and heights are read as metres. It reads no
coordinate system, so a grid laid out in feet or in degrees ran without an error and gave a
wrong flood (a 10 ft cell read as 10 m). When a .prj file sits beside the DEM (``dem.prj`` or
``dem.asc.prj``, the usual companion of an ESRI ASCII grid) its WKT is read here and a
horizontal unit other than the metre stops the load. A DEM with no .prj cannot be judged and
passes this check. Heights in feet in a metre system are not detected here; the deck's own
declaration (z_units/xy_units, checked by loaders.par.resolve_units) is the second check.

Standard library only.
"""
import re
from pathlib import Path

_UNIT_RE = re.compile(r'\b(?:LENGTHUNIT|UNIT)\s*\[\s*"([^"]*)"\s*,\s*([-+0-9.eE]+)', re.I)
_PROJECTED_RE = re.compile(r"\bPROJ(?:CS|CRS|ECTEDCRS)\s*\[", re.I)
_GEOGRAPHIC_RE = re.compile(r"^\s*(?:GEOGCS|GEOGCRS|GEODCRS|GEOGRAPHICCRS)\s*\[", re.I)
_VERTICAL_RE = re.compile(r"\bVERT(?:_CS|CS|CRS|ICALCRS)\s*\[", re.I)
_ANGLE_WORDS = ("degree", "radian", "grad", "gon", "arc")


def wkt_problem(wkt: str) -> str:
    """'' when the WKT is a projected system in metres or cannot be judged, else a sentence
    that says what it measures in."""
    text = wkt or ""
    m = _PROJECTED_RE.search(text)
    if not m:
        if _GEOGRAPHIC_RE.match(text):
            return "is in degrees of longitude and latitude"
        return ""
    part = text[m.start():]
    v = _VERTICAL_RE.search(part)
    if v:
        part = part[:v.start()]          # the height unit of a compound system is not the grid's
    unit = None
    for name, factor in _UNIT_RE.findall(part):
        if any(w in name.lower() for w in _ANGLE_WORDS):
            continue
        try:
            unit = (name, float(factor))
        except ValueError:
            pass
    if unit is None or abs(unit[1] - 1.0) <= 1e-4:
        return ""
    return f"measures in {unit[0] or 'a unit that is not the metre'} ({unit[1]:.10g} m)"


def prj_beside(dem: str | Path) -> Path | None:
    dem = Path(dem)
    for p in (dem.with_suffix(".prj"), Path(str(dem) + ".prj")):
        if p.is_file():
            return p
    return None


def check_dem_units(dem: str | Path) -> None:
    """Raise ValueError when the .prj beside `dem` says feet (or any unit but the metre) or
    degrees. No .prj: nothing is checked."""
    prj = prj_beside(dem)
    if prj is None:
        return
    problem = wkt_problem(prj.read_text(encoding="utf-8", errors="replace"))
    if problem:
        raise ValueError(
            f"{Path(dem).name}: its coordinate system ({prj.name}) {problem}. Segais computes "
            "in metres: the cell size and heights of the DEM and every length in the deck are "
            "read as metres, so this grid would run and give a wrong flood. Reproject the DEM "
            "to a metre system first (a UTM zone, for example gdalwarp -t_srs EPSG:26914 "
            "-tr 10 10) and convert heights in feet to metres. If the grid really is in metres "
            "and only the .prj is wrong, correct or remove the .prj.")
