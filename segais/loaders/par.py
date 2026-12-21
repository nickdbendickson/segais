"""Strict .par deck subset loader (.par / .asc / .bci / .bdy text decks).

Only keywords the solvers actually use are accepted.
Anything else raises immediately so a deck cannot silently drop physics.
"""
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from ..deck import Deck, Series, check_output_names, parse_flag
from ..units_check import check_dem_units


ALLOWED = {
    "demfile", "fpfric", "manningfile", "nfile",
    "inittm_depth", "bcifile", "bci", "bdyfile", "bdy",
    "sim_time", "simtime", "initial_tstep", "cfl", "theta",
    "massint", "saveint", "startfile", "start",
    "dirroot", "resroot", "physicalinflow", "1dfriction",
    "z_units", "xy_units",
}

# Unit names that resolve to metres. ESRI ASCII grids carry no unit field. Two checks
# run on every load: a .prj beside each grid is read by units_check.check_dem_units
# (horizontal unit; height unit too for grids of heights or depths), and the deck's
# z_units/xy_units declaration by resolve_units.
_METRE_UNITS = {"m", "metre", "metres", "meter", "meters"}
_FOOT_UNITS = {
    "ft", "foot", "feet", "usft", "usfeet", "ussurveyfoot", "surveyfoot",
    "intlfoot", "internationalfoot", "ussurveyfeet",
}


def _norm_unit(v: Any) -> str | None:
    if v is None:
        return None
    return str(v).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def _declare(axis: str, syntax: str) -> str:
    """How to declare metres for `axis` in this deck format."""
    if syntax == "toml":
        return f'{axis}_units = "metres" in the [domain] table'
    return f"'{axis}_units metres'"


def resolve_units(z_decl: Any, xy_decl: Any, syntax: str = "par") -> tuple[str, str]:
    """Resolve declared vertical/horizontal grid units, or refuse.

    Segais solves in SI (metres). An ESRI ASCII grid has no unit field, so a DEM in
    feet read as metres silently inflates every elevation and depth by ~3.28x, which
    flips the ACER TM-11 hazard class. Rather than guess or silently mis-scale, a
    *non-metre* declaration is refused here (convert the grid to metres first), and an
    *undeclared* unit raises a warning and is recorded as an unverified metre
    assumption. Returns the (vertical, horizontal) unit strings to stamp on the Deck
    and thence the run's stats.json. `syntax` ("par" or "toml") picks how the messages
    spell the declaration.
    """
    def one(decl: Any, axis: str) -> tuple[str, bool]:
        norm = _norm_unit(decl)
        if norm is None:
            return "metres (assumed; unverified)", True
        if norm in _METRE_UNITS:
            return "metres (declared)", False
        if norm in _FOOT_UNITS or "foot" in norm or "feet" in norm:
            if axis == "z":
                fix = ("Convert the heights to metres, one way only: multiply them by 0.3048 "
                       "(US survey feet: 0.3048006), keeping them as floating point (for "
                       "example gdal_calc.py --type=Float32), or, if the grid's .prj records "
                       "its vertical CRS in feet as WKT on NAVD88 or NGVD29, reproject to the "
                       "same vertical datum in metres, which GDAL 3.4 or later does by "
                       "converting them (in UTM zone 14N: gdalwarp -s_srs <the grid's .prj> "
                       "-t_srs EPSG:26914+5703 -ot Float32 for NAVD88, EPSG:26914+7968 for "
                       "NGVD29)")
            else:
                fix = ("Reproject the grid to a metre CRS, for example gdalwarp -s_srs <the "
                       "grid's .prj, or its CRS code if it has none, such as EPSG:2265> -t_srs "
                       "EPSG:26914 -ot Float32 -tr 10 10 (without a source CRS gdalwarp only "
                       "relabels the grid). If that CRS has a vertical CRS on NAVD88 or "
                       "NGVD29, keep it in metres in the target (EPSG:26914+5703 or "
                       "EPSG:26914+7968): GDAL 3.4 or later then converts heights in feet. "
                       "For any other vertical CRS add -novshift, or GDAL may shift the "
                       "heights to another datum or to ellipsoidal heights. Multiply heights "
                       "in feet that GDAL did not convert by 0.3048, keeping them as floating "
                       "point")
            raise ValueError(
                f"{axis}_units {decl!r} is feet: Segais solves in metres and does not "
                f"convert units. {fix}, then declare {_declare(axis, syntax)}. If the grid "
                "is already in metres, only change the declaration.")
        raise ValueError(
            f"unrecognised {axis}_units {decl!r}; supply a metre grid and declare "
            f"{_declare(axis, syntax)} (Segais solves in SI).")

    z_str, z_warn = one(z_decl, "z")
    xy_str, xy_warn = one(xy_decl, "xy")
    if z_warn or xy_warn:
        warnings.warn(
            "DEM units were not declared; Segais is assuming metres. A grid in feet "
            "read as metres inflates depths ~3.28x and can flip the hazard class. "
            "Declare z_units/xy_units (in a .toml deck, in its [domain] table) to "
            "silence this and record the basis in the run outputs.",
            stacklevel=3,
        )
    return z_str, xy_str
# Present on older Absaraka decks. They do not change any Segais step:
# acceleration selects ACC, hazard/elevoff/depthoff only shift published rasters.
IGNORED = {"acceleration", "hazard", "elevoff", "depthoff"}


def _read_par(path: str | Path) -> dict[str, Any]:
    par: dict[str, Any] = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            key = parts[0].lower()
            if key not in ALLOWED and key not in IGNORED:
                raise ValueError(
                    f"unsupported .par keyword '{parts[0]}' "
                    f"(Segais accepts only {sorted(ALLOWED | IGNORED)})"
                )
            if len(parts) == 1:
                par[key] = True
            elif len(parts) == 2:
                try:
                    par[key] = float(parts[1]) if "." in parts[1] else parts[1]
                except ValueError:
                    par[key] = parts[1]
            else:
                par[key] = parts[1:]
    return par


_ASC_KEYS = {"ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
             "cellsize", "nodata_value"}


def _read_asc(path: str | Path) -> tuple[np.ndarray, float, float, float, float]:
    """ESRI ASCII grid reader. Returns (data, xllcorner, yllcorner, cellsize, nodata).

    The header is the leading lines that start with a keyword. ncols, nrows, cellsize and
    one of xllcorner / xllcenter and of yllcorner / yllcenter are required; NODATA_value
    defaults to -9999. A centre coordinate is moved half a cell to the corner. The data
    must have exactly nrows rows of ncols values.
    """
    with open(path) as f:
        lines = f.readlines()
    header: dict[str, float] = {}
    first_data = 0
    for first_data, line in enumerate(lines):
        parts = line.split()
        if not parts:
            continue
        key = parts[0].lower()
        if not key[0].isalpha() or key in ("nan", "inf"):
            break
        if key not in _ASC_KEYS:
            raise ValueError(f"{path}: unknown grid header keyword '{parts[0]}'")
        if len(parts) != 2:
            raise ValueError(f"{path}: grid header line '{line.strip()}' is not 'keyword value'")
        try:
            header[key] = float(parts[1])
        except ValueError:
            raise ValueError(f"{path}: grid header '{key}' is not a number: {parts[1]!r}") from None
    else:
        first_data = len(lines)
    for need in ("ncols", "nrows", "cellsize"):
        if need not in header:
            raise ValueError(f"{path}: grid header has no '{need}'")
    for axis in ("x", "y"):
        if f"{axis}llcorner" not in header and f"{axis}llcenter" not in header:
            raise ValueError(f"{path}: grid header has neither {axis}llcorner nor {axis}llcenter")
    nx, ny = header["ncols"], header["nrows"]
    if nx != int(nx) or ny != int(ny) or nx < 1 or ny < 1:
        raise ValueError(f"{path}: ncols and nrows must be positive integers "
                         f"(got {header['ncols']}, {header['nrows']})")
    nx, ny = int(nx), int(ny)
    dx = float(header["cellsize"])
    if not dx > 0.0:
        raise ValueError(f"{path}: cellsize must be positive (got {dx})")
    data = np.loadtxt(lines[first_data:], ndmin=2)
    if data.shape != (ny, nx):
        raise ValueError(
            f"{path}: the header says {ny} rows of {nx} values but the data holds "
            f"{data.shape[0]} rows of {data.shape[1]}")
    xll = header["xllcorner"] if "xllcorner" in header else header["xllcenter"] - dx / 2.0
    yll = header["yllcorner"] if "yllcorner" in header else header["yllcenter"] - dx / 2.0
    return (data.astype(np.float64), float(xll), float(yll), dx,
            float(header.get("nodata_value", -9999)))


def _read_aux_asc(path: str | Path, what: str, xll: float, yll: float, dx: float,
                  dem: str | Path, r: int = 1) -> tuple[np.ndarray, float]:
    """Read an auxiliary grid (roughness, start depth, fine DEM) and refuse one that is not
    registered to the DEM: it must share the DEM's lower-left corner and have cellsize
    dx / r, each within a thousandth of its own cell. Returns (data, nodata).

    A same-shape grid clipped from a different origin, or at another resolution, used to
    load with only its array kept, so Manning values, start depths or sub-grid terrain
    landed in the wrong cells and nothing downstream could tell (the outputs carry the
    DEM's georeference).
    """
    arr, axll, ayll, adx, nodata = _read_asc(path)
    want = dx / max(int(r), 1)
    tol = 1e-3 * want
    problems = []
    if abs(adx - want) > tol:
        problems.append(f"cellsize {adx:g} (the DEM's is {dx:g}"
                        + (f", so {want:g} at r={r}" if r > 1 else "") + ")")
    if abs(axll - xll) > tol:
        problems.append(f"xllcorner {axll:g} (the DEM's is {xll:g})")
    if abs(ayll - yll) > tol:
        problems.append(f"yllcorner {ayll:g} (the DEM's is {yll:g})")
    if problems:
        raise ValueError(
            f"{path}: the {what} is not registered to the DEM {dem}: " + "; ".join(problems)
            + ". Its values would land in the wrong cells; clip or resample it to the DEM's "
            "grid (same origin" + (f", cellsize {want:g}" if r > 1 else " and cellsize") + ").")
    return arr, nodata


def load_par(par_path: str | Path) -> Deck:
    par_path = Path(par_path)
    wd = par_path.parent
    par = _read_par(par_path)

    dem = wd / (par.get("demfile") or "")
    if not dem.is_file():
        raise FileNotFoundError(f"DEM not found: {dem}")
    check_dem_units(dem)
    z, xll, yll, dx, nodata = _read_asc(dem)
    ny, nx = z.shape
    z_units, xy_units = resolve_units(par.get("z_units"), par.get("xy_units"))
    valid = np.isfinite(z) & ~np.isclose(z, nodata, atol=1e-4)

    n_def = float(par.get("fpfric", 0.05))
    n = np.full((ny, nx), n_def, dtype=np.float64)
    nfile = par.get("manningfile") or par.get("nfile")
    if nfile:
        check_dem_units(wd / nfile, heights=False, what="roughness grid")
        n_arr, n_nodata = _read_aux_asc(wd / nfile, "roughness grid", xll, yll, dx, dem)
        good = np.isfinite(n_arr) & ~np.isclose(n_arr, n_nodata, atol=1e-4) & (n_arr > 0)
        n = np.where(good, n_arr, n)

    h0 = None
    start = par.get("startfile") or par.get("start")
    if start:
        check_dem_units(wd / start, what="start grid")
        h_arr, h_nodata = _read_aux_asc(wd / start, "start grid", xll, yll, dx, dem)
        good = np.isfinite(h_arr) & ~np.isclose(h_arr, h_nodata, atol=1e-4)
        h0 = np.where(good, np.maximum(h_arr, 0.0), 0.0)

    sources: list[tuple[int, int, Series]] = []
    free: set[str] = set()
    bci = par.get("bcifile") or par.get("bci")
    if bci:
        free, pts = _read_bci(wd / bci, (xll, yll, xll + nx * dx, yll + ny * dx, dx))
        bdy = par.get("bdyfile") or par.get("bdy")
        series = _read_bdy(wd / bdy) if bdy else {}
        sources = _place_sources(pts, series, xll, yll, dx, ny, nx)

    sim_time = float(par.get("sim_time", par.get("simtime", 0.0)))
    dirroot = str(par.get("dirroot", "results"))
    resroot = str(par.get("resroot", "run"))
    check_output_names(dirroot, resroot)
    return Deck(
        z=z, n=n, dx=dx, xll=xll, yll=yll, nodata=nodata, valid=valid,
        z_units=z_units, xy_units=xy_units,
        sources=sources, free=free,
        sim_time=sim_time,
        initial_tstep=float(par.get("initial_tstep", 10.0)),
        cfl=float(par.get("cfl", 0.5)),
        theta=float(par["theta"]) if "theta" in par else None,
        massint=float(par.get("massint", 0.0)),
        # 0 = no depth snapshots. The old default, sim_time + 10, was frozen here before a
        # CLI --sim-time override, so lengthening a run switched snapshots on (#44).
        saveint=float(par.get("saveint", 0.0)),
        arr_depth=float(par.get("inittm_depth", 0.0)),
        physicalinflow=parse_flag(par.get("physicalinflow", False), "physicalinflow"),
        fric2d=not parse_flag(par.get("1dfriction", False), "1dfriction"),
        dirroot=dirroot,
        resroot=resroot,
        h0=h0,
    )


_EDGES = {"N": "north", "S": "south", "E": "east", "W": "west"}
_BCI_FORMS = ("'P x y QVAR name', 'P x y QFIX q', 'N|S|E|W x1 x2 FREE' (or 'E FREE'), "
              "'N|S|E|W x1 x2 CLOSED' and 'x y name'")

# A point source is (x, y, src): src is the name of a .bdy series or, for QFIX, a Series.
Point = tuple[float, float, str | Series]


def _read_bci(path: Path, extent: tuple[float, float, float, float, float] | None = None
              ) -> tuple[set[str], list[Point]]:
    """Return (free_edges, point_sources) from a .bci boundary file.

    Accepted lines (LISFLOOD-FP forms; keyword case does not matter):
        P x y QVAR name       point inflow from the .bdy series `name` (m2/s per unit width)
        P x y QFIX q          point inflow held at q (m2/s per unit width, like a .bdy value)
        N|S|E|W x1 x2 FREE    free-outflow edge. Segais opens the whole edge, so x1 x2 must
                              span it (x for N/S, y for E/W, within half a cell); `E FREE`
                              also works
        N|S|E|W x1 x2 CLOSED  the default (a wall): accepted, changes nothing
        x y name              plain point inflow (older decks)
    Anything else raises. Segais has no edge inflow (N/S/E/W QFIX/QVAR), no stage boundary
    (HFIX/HVAR) and no FREE slope value, and a deck must not lose a boundary silently (it
    used to: an unrecognised line was dropped and the run finished dry with no warning).
    extent = (xll, yll, xmax, ymax, cellsize) of the DEM, used to check FREE spans; None
    skips that check.
    """
    free: set[str] = set()
    pts: list[Point] = []
    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            k = parts[0].upper()

            def bad(why: str) -> ValueError:
                return ValueError(f"{path} line {lineno}: {why}: '{line}'. Segais accepts "
                                  f"{_BCI_FORMS}")

            def num(tok: str, what: str) -> float:
                try:
                    v = float(tok)
                except ValueError:
                    raise bad(f"{what} '{tok}' is not a number") from None
                if not np.isfinite(v):
                    raise bad(f"{what} '{tok}' is not finite")
                return v

            if k == "P":
                if len(parts) != 5:
                    raise bad("a point source needs 'P x y QVAR name' or 'P x y QFIX q'")
                x, y = num(parts[1], "x"), num(parts[2], "y")
                kind = parts[3].upper()
                if kind == "QVAR":
                    pts.append((x, y, parts[4]))
                elif kind == "QFIX":
                    q = num(parts[4], "QFIX flow")
                    pts.append((x, y, Series(np.array([0.0]), np.array([q]))))
                else:
                    raise bad(f"point boundary '{parts[3]}' is not supported (only QVAR and "
                              "QFIX are)")
                continue
            if k in _EDGES:
                if len(parts) == 2:
                    kind, span = parts[1].upper(), None
                elif len(parts) >= 4:
                    kind = parts[3].upper()
                    span = (num(parts[1], "x1"), num(parts[2], "x2"))
                else:
                    raise bad("an edge line needs 'N|S|E|W x1 x2 FREE' or 'N|S|E|W x1 x2 "
                              "CLOSED'")
                if kind not in ("FREE", "CLOSED"):
                    raise bad(f"edge boundary '{kind}' is not supported (only FREE and CLOSED "
                              "are: Segais has no edge inflow or stage boundary)")
                if len(parts) > 4:
                    raise bad(f"{kind} takes no value in Segais (a FREE slope is not used)")
                if kind == "CLOSED":
                    continue
                if span is not None and extent is not None:
                    xll, yll, xmax, ymax, dx = extent
                    along = "x" if k in "NS" else "y"
                    lo, hi = (xll, xmax) if k in "NS" else (yll, ymax)
                    a, b = min(span), max(span)
                    if a > lo + 0.5 * dx or b < hi - 0.5 * dx:
                        raise bad(f"Segais opens whole edges only: the {_EDGES[k]} edge runs "
                                  f"{along} {lo:g} to {hi:g} m but this line covers {a:g} to "
                                  f"{b:g}; write '{k} {lo:g} {hi:g} FREE' (or '{k} FREE')")
                free.add(k)
                continue
            if len(parts) == 3:
                try:
                    x, y = float(parts[0]), float(parts[1])
                except ValueError:
                    raise bad("unrecognised boundary line") from None
                pts.append((x, y, parts[2]))
                continue
            raise bad("unrecognised boundary line")
    return free, pts


def _place_sources(pts: list[Point], series: dict[str, Series], xll: float, yll: float,
                   dx: float, ny: int, nx: int) -> list[tuple[int, int, Series]]:
    """Map .bci point sources onto DEM cells and attach their series (a .bdy series by
    name, or the fixed Series a QFIX line carries)."""
    sources: list[tuple[int, int, Series]] = []
    ytop = yll + ny * dx
    for x, y, src in pts:
        label = src if isinstance(src, str) else f"QFIX at ({x:g}, {y:g})"
        i = int(np.floor((x - xll) / dx))
        j = int(np.floor((ytop - y) / dx))
        if not (0 <= i < nx and 0 <= j < ny):
            raise ValueError(f"source {label} outside DEM")
        if isinstance(src, Series):
            sources.append((j, i, src))
            continue
        if src not in series:
            raise ValueError(f"no series '{src}' in .bdy")
        sources.append((j, i, series[src]))
    return sources


# .bdy time units, seconds per unit. LISFLOOD-FP writes seconds / minutes / hours / days;
# the singular forms and the usual abbreviations are taken too, case does not matter.
# Anything else raises: a silent default of seconds used to run an `hours` hydrograph
# written as `hrs` 3600x too fast.
_BDY_UNITS = {
    "seconds": 1.0, "second": 1.0, "secs": 1.0, "sec": 1.0, "s": 1.0,
    "minutes": 60.0, "minute": 60.0, "mins": 60.0, "min": 60.0,
    "hours": 3600.0, "hour": 3600.0, "hrs": 3600.0, "hr": 3600.0, "h": 3600.0,
    "days": 86400.0, "day": 86400.0, "d": 86400.0,
}


def _read_bdy(path: Path) -> dict[str, Series]:
    """.bdy time series.

    Line 0 is a comment. Then name, `<n> <units>`, then `<value> <time>` pairs. The unit
    word is one of _BDY_UNITS (seconds when absent); an unknown unit raises.

    Each series needs at least one pair, exactly the n pairs it declares, finite numbers and
    times that never go backwards. Between its first and last time the flow is interpolated
    linearly; before the first and after the last time it holds the first and last value.
    """
    series: dict[str, Series] = {}
    with open(path) as f:
        lines = [ln.strip() for ln in f]
    i = 1
    while i < len(lines):
        name = lines[i]
        i += 1
        if not name or i >= len(lines):
            continue
        p = lines[i].split()
        i += 1
        if not p:
            continue
        try:
            nf = float(p[0])
        except ValueError:
            raise ValueError(f"{path}: series '{name}': '{lines[i - 1]}' is not "
                             "'<n> <units>'") from None
        if not np.isfinite(nf) or nf != int(nf) or nf < 1:
            raise ValueError(f"{path}: series '{name}' declares {p[0]} points; it needs at "
                             "least one")
        n = int(nf)
        unit = p[1].lower() if len(p) > 1 else "seconds"
        if unit not in _BDY_UNITS:
            raise ValueError(f"{path}: series '{name}': unknown time unit '{p[1]}' in "
                             f"'{lines[i - 1]}' (use seconds, minutes, hours or days)")
        scale = _BDY_UNITS[unit]
        ts, vs = [], []
        for k in range(n):
            if i >= len(lines):
                raise ValueError(f"{path}: series '{name}' declares {n} points but the file "
                                 f"ends after {k}")
            cols = lines[i].split()
            if len(cols) < 2:
                raise ValueError(f"{path}: series '{name}' point {k + 1} ('{lines[i]}') is "
                                 "not '<value> <time>'")
            try:
                v, t = float(cols[0]), float(cols[1]) * scale
            except ValueError:
                raise ValueError(f"{path}: series '{name}' point {k + 1} ('{lines[i]}') is "
                                 "not numeric") from None
            if not (np.isfinite(v) and np.isfinite(t)):
                raise ValueError(f"{path}: series '{name}' point {k + 1} is not finite")
            if ts and t < ts[-1]:
                raise ValueError(f"{path}: series '{name}' time goes backwards at point "
                                 f"{k + 1} ({t:g} s after {ts[-1]:g} s)")
            vs.append(v)
            ts.append(t)
            i += 1
        series[name] = Series(np.asarray(ts, float), np.asarray(vs, float))
    return series
