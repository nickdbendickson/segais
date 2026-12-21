"""TOML deck loader (primary interface) with CLI override support."""
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib  # type: ignore

from ..deck import Deck, Series, check_output_names, parse_flag
from ..units_check import check_dem_units
from .par import (_place_sources, _read_asc, _read_aux_asc, _read_bci, _read_bdy,
                  resolve_units)


def load_toml(path: str | Path, overrides: dict[str, Any] | None = None) -> Deck:
    path = Path(path)
    wd = path.parent
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    if overrides:
        _apply_overrides(cfg, overrides)

    domain = cfg.get("domain", {})
    dem = wd / domain["dem"]
    check_dem_units(dem)
    z, xll, yll, dx, nodata = _read_asc(dem)
    ny, nx = z.shape
    z_units, xy_units = resolve_units(domain.get("z_units"), domain.get("xy_units"),
                                      syntax="toml")
    valid = np.isfinite(z) & ~np.isclose(z, nodata, atol=1e-4)

    n_def = float(domain.get("roughness", 0.05))
    n = np.full((ny, nx), n_def, dtype=np.float64)
    # A --roughness override is the whole Manning field, as _apply_deck_overrides makes it
    # for a .par deck, so the roughness grid is then not applied (it used to overwrite the
    # override on every valid cell, which made the flag a silent no-op on these decks).
    if "roughness_file" in domain and not (overrides and "roughness" in overrides):
        check_dem_units(wd / domain["roughness_file"], heights=False, what="roughness grid")
        n_arr, n_nodata = _read_aux_asc(wd / domain["roughness_file"], "roughness grid",
                                        xll, yll, dx, dem)
        good = np.isfinite(n_arr) & ~np.isclose(n_arr, n_nodata, atol=1e-4) & (n_arr > 0)
        n = np.where(good, n_arr, n)

    h0 = None
    if "start" in domain:
        check_dem_units(wd / domain["start"], what="start grid")
        h_arr, h_nodata = _read_aux_asc(wd / domain["start"], "start grid", xll, yll, dx, dem)
        good = np.isfinite(h_arr) & ~np.isclose(h_arr, h_nodata, atol=1e-4)
        h0 = np.where(good, np.maximum(h_arr, 0.0), 0.0)

    sources: list[tuple[int, int, Series]] = []
    free: set[str] = set()
    src = cfg.get("sources", {})
    if "bci" in src:
        free, pts = _read_bci(wd / src["bci"], (xll, yll, xll + nx * dx, yll + ny * dx, dx))
        series = _read_bdy(wd / src["bdy"]) if "bdy" in src else {}
        sources = _place_sources(pts, series, xll, yll, dx, ny, nx)

    time = cfg.get("time", {})
    out = cfg.get("output", {})
    sim_time = float(time.get("sim_time", 0.0))
    dirroot = str(out.get("dirroot", "results"))
    resroot = str(out.get("resroot", "run"))
    check_output_names(dirroot, resroot)

    # NIT subgrid (optional)
    z_fine = None
    r = int(domain.get("r", 1))
    dx_fine = 0.0
    nodata_fine = -9999.0
    if "dem_fine" in domain:
        check_dem_units(wd / domain["dem_fine"], what="fine DEM")
        z_fine, nodata_fine = _read_aux_asc(wd / domain["dem_fine"], "fine DEM", xll, yll, dx,
                                            dem, r=r)
        if z_fine.shape != (ny * r, nx * r):
            raise ValueError(
                f"dem_fine is {z_fine.shape}; with r={r} it must be {(ny * r, nx * r)}")
        dx_fine = float(domain.get("dx_fine", dx / max(r, 1)))
        if abs(dx_fine - dx / max(r, 1)) > 1e-3 * dx_fine:
            raise ValueError(f"dx_fine = {dx_fine:g} but the DEM's cellsize {dx:g} at r={r} "
                             f"makes the fine cell {dx / max(r, 1):g} m (the fine DEM's own "
                             "cellsize); drop dx_fine or fix r")

    crest_x = crest_y = None
    if "face_crests" in domain:
        if z_fine is None:
            raise ValueError("face_crests needs dem_fine (it applies to the NIT face tables)")
        with np.load(wd / domain["face_crests"]) as fc:
            crest_x, crest_y = np.array(fc["crest_x"], float), np.array(fc["crest_y"], float)
        if crest_x.shape[:2] != (ny, nx + 1) or crest_y.shape[:2] != (ny + 1, nx):
            raise ValueError(f"face_crests has shapes {crest_x.shape} and {crest_y.shape}; "
                             f"the grid needs {(ny, nx + 1)} and {(ny + 1, nx)}")

    return Deck(
        z=z, n=n, dx=dx, xll=xll, yll=yll, nodata=nodata, valid=valid,
        z_units=z_units, xy_units=xy_units,
        sources=sources, free=free,
        sim_time=sim_time,
        initial_tstep=float(time.get("initial_tstep", 10.0)),
        cfl=float(time.get("cfl", 0.5)),
        theta=float(time["theta"]) if "theta" in time else None,
        massint=float(time.get("massint", 0.0)),
        saveint=float(out.get("saveint", 0.0)),      # 0 = no depth snapshots
        arr_depth=float(domain.get("arrival_depth", 0.0)),
        physicalinflow=parse_flag(src.get("physicalinflow", False), "physicalinflow"),
        fric2d=not parse_flag(domain.get("friction_1d", False), "friction_1d"),
        dirroot=dirroot,
        resroot=resroot,
        h0=h0,
        auto_crests=parse_flag(domain.get("auto_crests", True), "auto_crests"),
        crest_min_height=float(domain.get("crest_min_height", 0.15)),
        sinuosity=parse_flag(domain.get("sinuosity", True), "sinuosity"),
        sinuosity_exponent=float(domain.get("sinuosity_exponent", 1.5)),
        channel_area=float(domain.get("channel_area", 1.0e6)),
        froude_max=float(domain.get("froude_max", 0.0)),
        theta_min=float(domain.get("theta_min", 0.7)),
        slope_gate=(None if domain.get("slope_gate", (0.002, 0.005)) in (None, False, [])
                    else tuple(float(v) for v in domain.get("slope_gate", (0.002, 0.005)))),
        z_fine=z_fine,
        r=r,
        dx_fine=dx_fine,
        nodata_fine=nodata_fine,
        crest_x=crest_x,
        crest_y=crest_y,
        terrain=dict(cfg.get("terrain", {})),
    )


def _apply_overrides(cfg: dict, overrides: dict[str, Any]) -> None:
    """Flat CLI overrides: --sim-time, --cfl, --roughness, etc."""
    mapping = {
        "sim_time": ("time", "sim_time"),
        "cfl": ("time", "cfl"),
        "initial_tstep": ("time", "initial_tstep"),
        "roughness": ("domain", "roughness"),
        "arrival_depth": ("domain", "arrival_depth"),
        "saveint": ("output", "saveint"),
    }
    for key, value in overrides.items():
        if key in mapping:
            section, field = mapping[key]
            cfg.setdefault(section, {})[field] = value
