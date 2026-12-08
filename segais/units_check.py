"""Stop on a grid that is not in metres.

Segais computes in SI: a DEM's cell size and heights are read as metres. It does not
reproject or convert units, so a grid laid out in feet or in degrees ran without an error and
gave a wrong flood (a 10 ft cell read as 10 m). When a .prj file sits beside a grid
(``dem.prj`` or ``dem.asc.prj``, the usual companion of an ESRI ASCII grid) it is read here.
A horizontal unit other than the metre stops the load, as do degrees and a Mercator or Plate
Carree projection (Web Mercator), whose grid metres are not ground metres. For a grid of heights or depths the
vertical CRS is read too: a height unit other than the metre stops it.

A grid with no .prj cannot be judged and passes this check, and so does a .prj with no vertical
CRS: heights in feet under a .prj that does not say so cannot be seen here (reprojecting such a
grid with gdalwarp leaves its heights as they are). The deck's own declaration (z_units/xy_units,
checked by loaders.par.resolve_units) is the second check.

The messages say how to convert with GDAL, and they follow what GDAL 3.4 and later do: gdalwarp
converts the heights when it reads a vertical CRS in the source, shifting them when the target's
vertical datum differs, and with a 2-D target it may turn them into ellipsoidal heights. So a
target keeps the .prj's own vertical datum (NAVD88 or NGVD29) in metres, and for any other
datum the advice is -novshift and multiplying. GDAL's ASCII-grid driver reads only <stem>.prj in
WKT1/ESRI or ArcInfo form and without a byte-order mark, so the advised commands pass a WKT .prj
explicitly (-s_srs); GDAL never reads an ArcInfo .prj's Zunits, and reads only FEET, METERS or a
number as its Units. A local (site) system cannot be reprojected at all: it is rescaled.

Reads WKT (WKT1, ESRI and WKT2) and the old ArcInfo .prj ("Projection ... Units ..."). Standard
library only.
"""
import re
from pathlib import Path

_UNIT_RE = re.compile(r'\b(?:LENGTHUNIT|UNIT)\s*\[\s*"([^"]*)"\s*,\s*([-+0-9.eE]+)', re.I)
_PROJECTED_RE = re.compile(r"\bPROJ(?:CS|CRS|ECTEDCRS)\s*\[", re.I)
# Searched, not anchored: a compound (COMPD_CS / COMPOUNDCRS) or bound (BOUNDCRS) system wraps
# its geographic CRS. It is only consulted when no projected CRS is present.
_GEOGRAPHIC_RE = re.compile(r"\b(?:GEOGCS|GEOGCRS|GEODCRS|GEOGRAPHICCRS)\s*\[", re.I)
_LOCAL_RE = re.compile(r"\b(?:LOCAL_CS|ENGCRS|ENGINEERINGCRS)\s*\[", re.I)
_VERTICAL_RE = re.compile(r"\bVERT(?:_CS|CS|CRS|ICALCRS)\s*\[", re.I)
# A WKT2 BOUNDCRS follows its source CRS with the target CRS (WGS 84, in metres or degrees)
# and the transformation: neither says anything about the grid's own units.
_BOUND_TAIL_RE = re.compile(r"\b(?:TARGETCRS|ABRIDGEDTRANSFORMATION)\s*\[", re.I)
_METHOD_RE = re.compile(r'\b(?:PROJECTION|METHOD)\s*\[\s*"([^"]*)"', re.I)
_ANGLE_WORDS = ("degree", "radian", "grad", "gon", "arc")
_MERCATOR = ("is a Mercator projection, whose grid metres are ground metres only along its "
             "standard parallel (for Web Mercator, EPSG:3857, the equator: at 47-49 degrees "
             "north one of its grid metres is about 0.67 m on the ground)")
_EQUIRECT = ("is an equidistant cylindrical (Plate Carree) projection, whose east-west grid "
             "metres are ground metres only along its standard parallel (with the equator as "
             "that parallel, about 0.67 m on the ground at 47-49 degrees north)")
_DEGREES = "is in degrees of longitude and latitude"

# The ArcInfo .prj that older tools still write beside an ASCII grid: keyword lines, no WKT.
# A number for Units or Zunits is units per metre (3.2808 is the foot), as GDAL reads it.
_ARC_UNITS_RE = re.compile(r"^\s*Units\s+(\S+)", re.I | re.M)
_ARC_ZUNITS_RE = re.compile(r"^\s*Zunits\s+(\S+)", re.I | re.M)
_ARC_PROJECTION_RE = re.compile(r"^\s*Projection\s+(\S+)", re.I | re.M)
_ARC_WORDS = {"feet": 0.3048, "foot": 0.3048, "ft": 0.3048, "meters": 1.0, "meter": 1.0,
              "metres": 1.0, "metre": 1.0, "m": 1.0}
_ARC_ANGLES = {"dd", "dms", "ds", "radians", "seconds", "degrees"}
_ARC_GDAL_WORDS = {"feet", "meters"}      # the words GDAL's ArcInfo reader takes for Units

# The vertical part of a .prj that GDAL reaches through the ellipsoid (a geoid model or an
# ellipsoidal VERTCS): its datum is not one a target can simply keep.
_ELLIPSOIDAL_RE = re.compile(r"\b(?:SPHEROID|ELLIPSOID|EXTENSION)\s*\[|geoidgrids", re.I)
_DATUMS = {"NAVD88": ("navd88", "navd1988", "northamericanverticaldatum1988"),
           "NGVD29": ("ngvd29", "ngvd1929", "nationalgeodeticverticaldatum1929")}

# The example targets the messages give (North Dakota east of 102 W: UTM zone 14N), with each
# vertical datum in metres: EPSG:5703 is NAVD88 height, EPSG:7968 NGVD29 height (m).
_TARGET_2D = "EPSG:26914"
_TARGETS_3D = {"NAVD88": "EPSG:26914+5703", "NGVD29": "EPSG:26914+7968"}
_FLOAT = "keeping them as floating point (for example gdal_calc.py --type=Float32)"


def _is_wkt(text: str) -> bool:
    return "[" in text


def _clean(wkt: str) -> str:
    return (wkt or "").lstrip("\ufeff")       # a UTF-8 byte-order mark, decoded


def _first(*matches):
    found = [m for m in matches if m is not None]
    return min(found, key=lambda m: m.start()) if found else None


def _own_system(text: str) -> tuple[str, str]:
    """The kind of the grid's own horizontal system ('projected', 'geographic', 'local', or ''
    when the WKT names none) and the WKT of that system alone."""
    if not _is_wkt(text):
        return "", ""
    m = _PROJECTED_RE.search(text)
    kind = "projected"
    if not m:
        # The first system named is the grid's own: a bound CRS names its source first.
        g, loc, v = (_GEOGRAPHIC_RE.search(text), _LOCAL_RE.search(text),
                     _VERTICAL_RE.search(text))
        m = _first(g, loc, v)
        if m is None or m is v:
            return "", ""
        kind = "geographic" if m is g else "local"
    part = text[m.start():]
    for tail in (_VERTICAL_RE, _BOUND_TAIL_RE):
        c = tail.search(part)
        if c:
            part = part[:c.start()]   # the heights' unit and a bound target are not the grid's
    return kind, part


def _horizontal_unit(part: str) -> tuple[str, float] | None:
    """(name, metres per unit) of a projected or local system's unit, from _own_system."""
    unit = None
    for name, factor in _UNIT_RE.findall(part):
        if any(w in name.lower() for w in _ANGLE_WORDS):
            continue
        try:
            unit = (name, float(factor))
        except ValueError:
            pass
    return unit


def wkt_problem(wkt: str) -> str:
    """'' when the .prj is a projected (or local) system in ground metres or cannot be judged,
    else a phrase that says what it measures in."""
    text = _clean(wkt)
    if not _is_wkt(text):
        return _arcinfo_problem(text)
    kind, part = _own_system(text)
    if not kind:
        return ""
    if kind == "geographic":
        return _DEGREES
    method = _METHOD_RE.search(part)
    if method and _is_mercator(method.group(1)):
        return _MERCATOR
    if method and _is_equirectangular(method.group(1)):
        return _EQUIRECT
    unit = _horizontal_unit(part)
    if unit is None or _is_metre(unit[1]):
        return ""
    return f"measures in {unit[0] or 'a unit that is not the metre'} ({unit[1]:.10g} m)"


def _is_mercator(method: str) -> bool:
    name = method.lower()
    return "mercator" in name and "transverse" not in name and "oblique" not in name


def _is_equirectangular(method: str) -> bool:
    name = re.sub(r"[^a-z]", "", method.lower())
    return any(w in name for w in ("equirectangular", "equidistantcylindrical", "platecarree"))


def _q(name: str) -> str:
    """A file name as it can be pasted into a shell command."""
    return f'"{name}"' if any(c.isspace() for c in name) else name


def _is_metre(factor: float) -> bool:
    return abs(factor - 1.0) <= 1e-4


def _arc_factor(value: str) -> float | None:
    """Metres per unit of an ArcInfo Units / Zunits value, or None when it cannot be read."""
    v = value.lower()
    if v in _ARC_WORDS:
        return _ARC_WORDS[v]
    try:
        per_metre = float(v)
    except ValueError:
        return None
    return 1.0 / per_metre if per_metre > 0 else None


def _arc_unit(keyword: str, value: str, factor: float) -> str:
    if value.lower() in ("feet", "foot", "ft"):
        return "feet (0.3048 m)"
    return f"a unit of {factor:.6g} m ({keyword} {value})"


def _arcinfo_problem(text: str) -> str:
    proj = _ARC_PROJECTION_RE.search(text)
    if proj is None:
        return ""
    kind = proj.group(1).lower()
    if kind == "geographic":
        return _DEGREES
    if kind == "mercator":
        return _MERCATOR
    if kind in ("equirectangular", "platecarree", "equidistant_cylindrical"):
        return _EQUIRECT
    units = _ARC_UNITS_RE.search(text)
    if units is None:
        return ""
    if units.group(1).lower() in _ARC_ANGLES:
        return _DEGREES
    f = _arc_factor(units.group(1))
    if f is None or _is_metre(f):
        return ""
    return "measures in " + _arc_unit("Units", units.group(1), f)


def _vertical_unit(text: str) -> tuple[str, float] | None:
    """(name, metres per unit) of the heights' unit, or None when the .prj gives none."""
    if not _is_wkt(text):
        z = _ARC_ZUNITS_RE.search(text)
        f = _arc_factor(z.group(1)) if z else None
        return (_arc_unit("Zunits", z.group(1), f), f) if f is not None else None
    v = _VERTICAL_RE.search(text)
    if not v:
        return None
    for name, factor in _UNIT_RE.findall(text[v.start():]):
        if any(w in name.lower() for w in _ANGLE_WORDS):
            continue
        try:
            return name, float(factor)
        except ValueError:
            continue
    return None


def vertical_problem(wkt: str) -> str:
    """'' when the .prj has no vertical CRS, or its height unit is the metre or cannot be read,
    else a phrase that says what the heights are measured in."""
    text = _clean(wkt)
    unit = _vertical_unit(text)
    if unit is None or _is_metre(unit[1]):
        return ""
    if not _is_wkt(text):
        return unit[0]
    return f"{unit[0] or 'a unit that is not the metre'} ({unit[1]:.10g} m)"


def has_vertical_crs(wkt: str) -> bool:
    """True when GDAL can see a vertical CRS in this .prj (a WKT one; GDAL ignores Zunits)."""
    text = _clean(wkt)
    return _is_wkt(text) and _VERTICAL_RE.search(text) is not None


def vertical_datum(wkt: str) -> str:
    """'NAVD88' or 'NGVD29' when the .prj's vertical CRS is plainly on that datum, else '' (no
    vertical CRS, another datum, or one GDAL reaches through the ellipsoid: a geoid model, a
    bound CRS or an ellipsoidal VERTCS). A target on the same datum in metres then only
    changes the unit; for any other, GDAL may shift the heights."""
    text = _clean(wkt)
    v = _VERTICAL_RE.search(text) if _is_wkt(text) else None
    if v is None or _BOUND_TAIL_RE.search(text, v.start()):
        return ""
    part = text[v.start():]
    if _ELLIPSOIDAL_RE.search(part):
        return ""
    flat = re.sub(r"[^a-z0-9]", "", part.lower())
    for datum, names in _DATUMS.items():
        if any(n in flat for n in names):
            return datum
    return ""


def prj_beside(dem: str | Path) -> Path | None:
    dem = Path(dem)
    for p in (dem.with_suffix(".prj"), Path(str(dem) + ".prj"),
              dem.with_suffix(".PRJ"), Path(str(dem) + ".PRJ")):
        if p.is_file():
            return p
    return None


def check_dem_units(dem: str | Path, heights: bool = True, what: str = "DEM") -> None:
    """Raise ValueError when the .prj beside the grid `dem` says feet (or any unit but the
    metre), degrees or a Mercator projection for its horizontal coordinates, or, when `heights`
    (a grid of heights or depths), heights in a unit other than the metre. No .prj: nothing
    is checked. `what` names the grid in the message (DEM, fine DEM, roughness grid, start
    grid)."""
    prj = prj_beside(dem)
    if prj is None:
        return
    raw = prj.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    wkt = _clean(raw.decode("utf-8", errors="replace"))
    dem = Path(dem)
    name = dem.name
    problem = wkt_problem(wkt)
    vproblem = vertical_problem(wkt) if heights else ""
    vfactor = (_vertical_unit(wkt) or ("", 0.3048))[1]
    kind, part = _own_system(wkt)
    tail = ("If the grid really is in metres and only the .prj is wrong, correct or remove "
            "the .prj.")
    if problem:
        lead = (f"{name}: its coordinate system ({prj.name}) {problem}. Segais computes "
                "in metres: the cell size and heights of the DEM and every length in the deck "
                "are read as metres, so this grid would run and give a wrong flood. ")
        if kind == "local":
            raise ValueError(lead + _rescale_local(part, what, heights, vproblem, vfactor, wkt)
                             + tail)
        target, extra, note = _target_and_heights(wkt, heights, vproblem, vfactor)
        cmd, how = _warp(dem, prj, wkt, target, bom, extra)
        raise ValueError(
            f"{lead}Reproject the {what} to a metre system first (a UTM zone or a State Plane "
            f"zone in metres), for example {cmd}, with -tr and -te so that it lines up with the "
            f"deck's other grids. {how}{note}{tail}")
    if not vproblem:
        return
    lead = (f"{name}: its {'.prj' if not _is_wkt(wkt) else 'vertical coordinate system'} "
            f"({prj.name}) gives the heights in {vproblem}. Segais computes in metres: the "
            f"{what}'s values are read as metres, so this grid would run and give a wrong "
            "flood. ")
    if not _is_wkt(wkt):
        raise ValueError(
            f"{lead}GDAL does not read Zunits, so reprojecting would not convert them: multiply "
            f"the values by the metres per unit ({vfactor:.7g}), {_FLOAT}, and set Zunits to "
            f"METERS in the .prj. {tail}")
    datum = vertical_datum(wkt)
    if kind == "projected" and datum:
        target = _TARGETS_3D[datum]
        cmd, how = _warp(dem, prj, wkt, target, bom, "")
        raise ValueError(
            f"{lead}Convert the values to metres in one of two ways, not both. Either reproject "
            f"them to {datum} in metres, keeping the horizontal system and the grid's cells: "
            f"for a grid in UTM zone 14N, {cmd} with -tr and -te set to the grid's own; GDAL "
            f"3.4 or later converts the values. {how}Or multiply them by {vfactor:.7g}, "
            f"{_FLOAT}, and then give the grid a .prj on {datum} in metres, without "
            f"reprojecting (gdal_translate -a_srs {target} for UTM zone 14N). {tail}")
    if kind == "local":
        why = ("Its horizontal system is a local (site) one, which no transformation links to "
               "a map projection: do not reproject it or give it a UTM .prj. ")
    elif datum:
        why = "This .prj names no horizontal system for gdalwarp to keep. "
    else:
        why = ("Do not reproject to convert them: this .prj's vertical datum is not NAVD88 or "
               "NGVD29, or GDAL reaches it through the ellipsoid, so GDAL 3.4 or later may "
               "also shift the values to another datum or to ellipsoidal heights. ")
    raise ValueError(
        f"{lead}Multiply the values by {vfactor:.7g}, {_FLOAT}, then change the vertical "
        f"unit in the .prj to metres, or remove its vertical CRS. {why}{tail}")


def _rescale_local(part: str, what: str, heights: bool, vproblem: str, vfactor: float,
                   wkt: str) -> str:
    """How to put a grid in a local (site) system into metres: no transformation links such
    a system to a map projection, so gdalwarp cannot reproject it."""
    factor = (_horizontal_unit(part) or ("", 0.3048))[1]
    s = ("Its coordinate system is a local (site) one, which no transformation links to a map "
         f"projection, so gdalwarp cannot reproject it: rescale the {what} instead. Multiply "
         f"xllcorner, yllcorner and cellsize in its header by {factor:.10g} (the metres per "
         "unit), then give it a .prj with the same site system in metres, or none. ")
    if heights and vproblem:
        s += f"Its heights are in {vproblem}: multiply them by {vfactor:.7g} too, {_FLOAT}. "
    elif heights and not has_vertical_crs(wkt):
        s += ("If its heights are in feet too, multiply them by 0.3048 (US survey feet: "
              f"0.3048006), {_FLOAT}. ")
    return s


def _warp(dem: Path, prj: Path, wkt: str, target: str, bom: bool,
          extra: str) -> tuple[str, str]:
    """The gdalwarp command for this grid, and what to do first so that GDAL reads its .prj.
    GDAL's ASCII-grid driver reads only <stem>.prj in WKT1/ESRI or ArcInfo form, so a WKT
    .prj is passed with -s_srs (which does not take an ArcInfo .prj). Neither reads a .prj
    that starts with a byte-order mark."""
    opts = f"-t_srs {target}" + (f" {extra}" if extra else "") + " -ot Float32"
    first = ""
    if bom:
        first = (f"{prj.name} starts with a byte-order mark, which GDAL refuses with -s_srs "
                 "and ignores beside the grid: save it again without one (as ASCII, or UTF-8 "
                 "without a BOM) first. ")
    if _is_wkt(wkt):
        return (f"gdalwarp -s_srs {_q(prj.name)} {opts}",
                first + "-s_srs hands GDAL the .prj, which its ASCII-grid driver does not read "
                "in every form or name. ")
    own = dem.with_suffix(".prj").name
    if prj.name.lower() != own.lower():
        first += f"GDAL reads an ArcInfo .prj only as {own}: rename {prj.name} first. "
    units = _ARC_UNITS_RE.search(wkt)
    if units and units.group(1).lower() not in _ARC_GDAL_WORDS and \
            _ARC_WORDS.get(units.group(1).lower(), 1.0) != 1.0:
        first += (f"GDAL reads 'Units {units.group(1)}' as metres: change it to 'Units FEET' "
                  "first. ")
    return f"gdalwarp {opts}", first


def _target_and_heights(wkt: str, heights: bool, vproblem: str,
                        vfactor: float) -> tuple[str, str, str]:
    """The example target and extra gdalwarp option for the horizontal-unit message, and what
    reprojecting does to the grid's values."""
    vertical = has_vertical_crs(wkt)
    if not heights:
        if vertical:
            return _TARGET_2D, "-novshift", ("-novshift matters: this .prj records a vertical "
                                             "CRS, and without it GDAL 3.4 or later treats the "
                                             "grid's values as heights and converts them. ")
        return _TARGET_2D, "", ""
    datum = vertical_datum(wkt)
    if datum and vproblem:
        return _TARGETS_3D[datum], "", (
            f"This .prj records heights in {vproblem} on {datum}: with a target on the same "
            "vertical datum in metres, as here, GDAL 3.4 or later converts them as it "
            "reprojects. Do not convert them again. ")
    if datum:
        return _TARGETS_3D[datum], "", (
            f"This .prj records a vertical CRS on {datum}: keep that datum in the target, as "
            "here, or GDAL 3.4 or later may turn the heights into ellipsoidal heights. ")
    if vertical and vproblem:
        return _TARGET_2D, "-novshift", (
            f"This .prj records heights in {vproblem} on a vertical datum other than NAVD88 or "
            "NGVD29, or one GDAL reaches through the ellipsoid: -novshift stops GDAL 3.4 or "
            "later from shifting them, so multiply them by "
            f"{vfactor:.7g} afterwards, {_FLOAT}. ")
    if vertical:
        return _TARGET_2D, "-novshift", (
            "-novshift matters: this .prj records a vertical CRS other than NAVD88 or NGVD29, "
            "or one GDAL reaches through the ellipsoid, and without it GDAL 3.4 or later may "
            "shift the heights to another datum or to ellipsoidal heights. ")
    if vproblem:                                 # an ArcInfo Zunits that GDAL does not read
        return _TARGET_2D, "", (
            f"This .prj gives the heights in {vproblem}, which GDAL does not read: "
            "reprojecting leaves them as they are, so also multiply them by the metres per unit "
            f"({vfactor:.7g}), {_FLOAT}, and set Zunits to METERS. ")
    if not _is_wkt(wkt) and _ARC_ZUNITS_RE.search(wkt) and \
            (_vertical_unit(wkt) or ("", 0.0))[1] == 1.0:
        return _TARGET_2D, "", ""                # ArcInfo Zunits METERS: heights are metres
    return _TARGET_2D, "", (
        "This .prj records no vertical CRS, so reprojecting leaves the heights as they are: if "
        f"they are in feet, also multiply them by 0.3048 (US survey feet: 0.3048006), {_FLOAT}. ")
