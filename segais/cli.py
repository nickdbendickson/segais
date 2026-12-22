"""Segais command-line interface.

    segais run deck.par
    segais run deck.toml --sim-time 86400 --cfl 0.4
    segais run deck.par --solver nit
    segais run deck.par --solver nit --backend cpu
    segais run deck.toml --solver nit --path
    segais run deck.par --solver coc     (or acc, coa, coh)
    segais condition deck.toml           (condition the fine DEM with SegaisGrid; see segais/grid)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .loaders.par import load_par
from .loaders.toml import load_toml


def _apply_deck_overrides(deck, overrides: dict | None):
    if not overrides:
        return deck
    if "sim_time" in overrides:
        deck.sim_time = float(overrides["sim_time"])
    if "cfl" in overrides:
        deck.cfl = float(overrides["cfl"])
    if "initial_tstep" in overrides:
        deck.initial_tstep = float(overrides["initial_tstep"])
    if "arrival_depth" in overrides:
        deck.arr_depth = float(overrides["arrival_depth"])
    if "saveint" in overrides:
        deck.saveint = float(overrides["saveint"])
    if "roughness" in overrides:
        deck.n = np.full_like(deck.n, float(overrides["roughness"]), dtype=np.float64)
    return deck


def _write_stats(directory: Path, resroot: str, stats: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    clean = {}
    for k, v in stats.items():
        if k.startswith("_"):
            continue
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        clean[k] = v
    (directory / f"{resroot}.stats.json").write_text(json.dumps(clean, indent=2) + "\n")


def _run_nit_ref(deck, dt: float | None = None, path: bool = False, backend: str = "auto",
                 out_dir: Path | None = None, face_rule: str = "slope",
                 friction: str = "compound", log=None):
    """NIT reference path. Uses fine DEM + r when present; otherwise r=1.

    path=True selects the 4-connected flood-fill face depths (NumPy only; same result as the
    "subedge" rule, kept as a cross-check). face_rule "slope" (default), "subedge" (the rule
    before 2026-12-04) or "sill" (the rule before 2026-12-03), friction "compound" (default) or "mean": see engine_nit_ref.
    backend "cpu" uses the compiled OpenMP kernel; "auto" uses it when it builds and
    otherwise runs on NumPy (the kernel is built before the time loop, so a missing C++
    compiler falls back cleanly). log(message) is told when a fallback happens.
    Point sources come from the deck (.bci / .bdy). The step is
    cfl * dx / max(sqrt(gh), face speed), held to the next hydrograph time.
    Writes <resroot>.max (depth) and <resroot>.maxVc (faster-face speed).
    """
    from .kernel.nit_tables import build_tables, cell_volume
    from .kernel.engine_nit_ref import (
        nit_step, add_source_volume, depth_from_eta, cell_speed, suggest_dt,
        wall_nodata, free_edge_outflow,
    )
    from .asc import write_asc as _write_asc, NODATA
    from .core.params import resolve_cfl

    auto_rec = None
    sin_rec = None
    sin_mult = None
    # No-data cells become walls so they never take water (they used to be -9999 m pits).
    z_coarse, valid = wall_nodata(deck.z, deck.nodata, deck.valid)
    if deck.z_fine is not None and deck.r > 1:
        z_fine, ok_fine = wall_nodata(deck.z_fine, deck.nodata_fine)
        ny_c, nx_c = deck.z.shape
        # a coarse cell is valid while any of its sub-cells is
        valid &= ok_fine.reshape(ny_c, deck.r, nx_c, deck.r).any(axis=(1, 3))
        if not valid.any():
            raise ValueError("no coarse cell has a valid sub-cell")
        z_fine = np.where(np.repeat(np.repeat(valid, deck.r, 0), deck.r, 1), z_fine,
                          float(z_fine.max()))
        crest_x, crest_y = deck.crest_x, deck.crest_y
        if crest_x is None and crest_y is None and getattr(deck, "auto_crests", True):
            # barriers hidden inside coarse cells go onto the nearer face; without this a
            # road or embankment that runs through a cell is no barrier at all
            from .grid.condition import Conditioner
            tc = time.perf_counter()
            cond = Conditioner(z_fine, dx_fine=deck.dx_fine, r=deck.r, nodata=None)
            auto_rec = cond.auto_crests(min_height=float(getattr(deck, "crest_min_height", 0.15)))
            crest_x, crest_y = cond.result().face_crests()
            auto_rec = {k: auto_rec[k] for k in ("cells_with_hidden_barrier", "faces_raised",
                                                  "largest_leak_m", "min_height_m")}
            auto_rec["scan_s"] = time.perf_counter() - tc
        tables = build_tables(z_fine, r=deck.r, dx_fine=deck.dx_fine,
                              crest_x=crest_x, crest_y=crest_y)
        if getattr(deck, "sinuosity", True):
            # channel meanders the coarse cells cannot draw: n * sinuosity ** exponent
            from .grid.sinuosity import cell_sinuosity
            tc = time.perf_counter()
            sres = cell_sinuosity(z_fine, deck.dx_fine, deck.r,
                                  channel_area=float(getattr(deck, "channel_area", 1.0e6)))
            sin_mult = sres["sinuosity"] ** float(getattr(deck, "sinuosity_exponent", 1.5))
            sin_rec = {k: sres[k] for k in ("channel_cells", "mean_in_channel_cells", "max",
                                            "channel_area_m2", "chord_cells")}
            sin_rec["exponent"] = float(getattr(deck, "sinuosity_exponent", 1.5))
            sin_rec["scan_s"] = time.perf_counter() - tc
    else:
        tables = build_tables(z_coarse, r=1, dx_fine=deck.dx)
    h0 = np.broadcast_to(np.asarray(deck.h0 if deck.h0 is not None else 0.0, float),
                         z_coarse.shape)
    # Start surface: dry cells sit at their lowest sub-cell. A start depth is measured from
    # the coarse DEM, as before (never below the lowest sub-cell). Before 2026-12-04 a dry
    # cell started at the coarse DEM, so a block-mean coarse DEM over a fine DEM began the
    # run with a film of water over the lower part of every cell.
    eta = np.where(valid & (h0 > 0.0), np.maximum(z_coarse + h0, tables["zbed"]),
                   tables["zbed"])
    for j, i, _s in deck.sources:
        if not valid[j, i]:
            raise ValueError(f"source cell ({j}, {i}) is a no-data cell")

    eta = np.array(eta, dtype=np.float64, copy=True)
    n_field = np.asarray(deck.n, float)
    if n_field.shape != eta.shape:
        raise ValueError(
            f"roughness shape {n_field.shape} does not match the coarse grid {eta.shape}"
        )
    if sin_mult is not None:
        n_field = n_field * sin_mult
    ny, nx = eta.shape
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    h = depth_from_eta(eta, tables)
    h_max = h.copy()
    vel_max = np.zeros_like(h)
    # arrival and time of maximum, in seconds while running (written in hours, as
    # .inittm / .maxtm are elsewhere); -1 = not yet
    arr_depth = float(getattr(deck, "arr_depth", 0.0) or 0.0)
    t_arr = np.where(h > arr_depth, 0.0, -1.0)
    t_max = np.where(h > 0.0, 0.0, -1.0)
    saveint = float(getattr(deck, "saveint", 0.0) or 0.0)
    do_save = out_dir is not None and 0.0 < saveint <= deck.sim_time
    k_save = 1
    adv_on = bool(getattr(deck, "advection", False))
    use_cpu = backend in ("cpu", "auto") and not path
    cpu_note = None
    if use_cpu:
        try:
            from .kernel.nit_backend import nit_step_cpu, nit_speed_cpu, nit_track_cpu, prepare
            # The import alone never compiles; build (or load the cached library) here so
            # that "no C++ compiler" is caught by this guard and not raised from the first
            # speeds() call below, which sits outside both guards.
            prepare()
        except Exception as e:
            if backend == "cpu":
                raise
            use_cpu = False
            cpu_note = str(e)
            if log:
                log(f"compiled NIT backend unavailable ({e}); using numpy")
    V0 = float(np.sum(cell_volume(eta, tables)))
    vol_in = 0.0
    vol_out = 0.0
    qfree: dict = {}
    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    dt_max = float(dt if dt is not None else deck.initial_tstep)
    if not dt_max > 0.0:
        raise ValueError(f"initial_tstep must be positive (got {dt_max})")
    cfl = resolve_cfl(deck.cfl)
    last_dt = dt_max
    min_dt = dt_max
    from .kernel.engine_nit_ref import storage_rate

    def speeds():
        """(cell speed field, largest storage rate) for the current state."""
        if use_cpu:
            return nit_speed_cpu(eta, qx, qy, tables, face_rule)
        return (cell_speed(eta, qx, qy, tables, face_rule),
                storage_rate(eta, tables, face_rule))

    zbed = np.ascontiguousarray(tables["zbed"], dtype=np.float64)

    def track(vcell):
        """Update h, h_max, t_max, t_arr, vel_max for time t; (largest depth, speed)."""
        nonlocal h, h_max, t_max, t_arr, vel_max
        if use_cpu:
            return nit_track_cpu(eta, zbed, vcell, t, arr_depth, h, h_max, t_max, t_arr,
                                 vel_max)
        h = depth_from_eta(eta, tables)
        up = h > h_max
        t_max = np.where(up, t, t_max)
        h_max = np.maximum(h_max, h)
        t_arr = np.where((t_arr < 0.0) & (h > arr_depth), t, t_arr)
        vel_max = np.maximum(vel_max, vcell)
        return (float(h.max()) if h.size else 0.0, float(vcell.max()) if vcell.size else 0.0)

    vcell, rate = speeds()
    hbig = float(h.max()) if h.size else 0.0
    vbig = float(vcell.max()) if vcell.size else 0.0
    # experimental NIT knobs (2026-12-04), off unless the deck sets them
    knobs = {"froude_max": float(getattr(deck, "froude_max", 0.0) or 0.0)}  # deck.froude_max
    gate = getattr(deck, "slope_gate", None)
    step_knobs = dict(knobs,
                      thin_cap=float(getattr(deck, "thin_cap", 0.0) or 0.0),
                      fric_seed=bool(getattr(deck, "fric_seed", False)),
                      slope_gate=None if gate is None else (float(gate[0]), float(gate[1])),
                      theta_min=float(getattr(deck, "theta_min", 0.0) or 0.0),
                      thin_slope=float(getattr(deck, "thin_slope", 0.0) or 0.0))
    while t < deck.sim_time - 1e-12:
        step = suggest_dt(eta, qx, qy, tables, cfl, dt_max, t, deck.sources, face_rule,
                          signals=(vbig, rate, hbig))
        step = min(step, deck.sim_time - t)
        if do_save:
            step = min(step, k_save * saveint - t)
        if deck.physicalinflow and deck.sources:
            vol_in += add_source_volume(eta, tables, deck.sources, t, step)
        try:
            if use_cpu:
                eta, qx, qy = nit_step_cpu(eta, qx, qy, tables, step, n=n_field,
                                           face_rule=face_rule, friction=friction,
                                           advection=adv_on, **step_knobs)
            else:
                eta, qx, qy = nit_step(eta, qx, qy, tables, step, n=n_field, path=path,
                                       face_rule=face_rule, friction=friction,
                                       advection=adv_on, **step_knobs)
        except Exception as e:
            if backend != "auto" or not use_cpu:
                raise
            use_cpu = False
            cpu_note = str(e)
            if log:
                log(f"compiled NIT backend failed at t={t:g} s ({e}); finishing on numpy")
            eta, qx, qy = nit_step(eta, qx, qy, tables, step, n=n_field, path=path,
                                   face_rule=face_rule, friction=friction,
                                   advection=adv_on, **step_knobs)
        if (not deck.physicalinflow) and deck.sources:
            vol_in += add_source_volume(eta, tables, deck.sources, t, step)
        if deck.free:
            vol_out += free_edge_outflow(eta, qfree, tables, deck.free, n_field, step,
                                          face_rule, friction, **knobs)
        t += step
        vcell, rate = speeds()
        hbig, vbig = track(vcell)
        if do_save and t >= k_save * saveint - 1e-9:
            out_dir.mkdir(parents=True, exist_ok=True)
            _write_asc(str(out_dir / f"{deck.resroot}-{k_save:04d}.wd"),
                       np.where(valid, h, NODATA), deck.xll, deck.yll, deck.dx)
            k_save += 1
        steps += 1
        last_dt = step
        min_dt = min(min_dt, step)
    wall = time.perf_counter() - t0
    V1 = float(np.sum(cell_volume(eta, tables)))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        root = str(out_dir / deck.resroot)
        _write_asc(root + ".max", np.where(valid, h_max, NODATA), deck.xll, deck.yll, deck.dx)
        _write_asc(root + ".maxVc", np.where(valid, vel_max, NODATA), deck.xll, deck.yll, deck.dx)
        for ext, tt in ((".inittm", t_arr), (".maxtm", t_max)):
            _write_asc(root + ext, np.where(valid & (tt >= 0.0), tt / 3600.0, NODATA),
                       deck.xll, deck.yll, deck.dx, fmt="%.5f")
    which = "cpu" if use_cpu else "numpy"
    stats = {
        "steps": steps,
        "wall_s": wall,
        "mass_error_m3": V1 - V0 - vol_in + vol_out,
        "final_volume": V1,
        "vol_in_m3": vol_in,
        "vol_out_m3": vol_out,
        "free_edges": "".join(sorted(deck.free)),
        "max_depth_m": float(np.nanmax(h_max)) if h_max.size else 0.0,
        "max_velocity_mps": float(np.nanmax(vel_max)) if vel_max.size else 0.0,
        "min_dt_s": min_dt if steps else None,
        "last_dt_s": last_dt if steps else None,
        "t_end_s": t,
        "backend": which,
        "solver": "nit",
        "face_rule": "path" if (path and not use_cpu) else face_rule,
        "friction": friction,
        "auto_crests": auto_rec if auto_rec is not None else "off",
        "sinuosity": sin_rec if sin_rec is not None else "off",
    }
    if cpu_note and which == "numpy" and backend == "auto":
        stats["backend_note"] = cpu_note
    return stats


def _copy_fine_prj(deck_path: Path, grids) -> None:
    """Give the conditioned grids the fine DEM's .prj, so a deck that loads them is still
    unit-checked."""
    import shutil
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        import tomli as tomllib  # type: ignore
    from .units_check import prj_beside
    with open(deck_path, "rb") as f:
        src = tomllib.load(f).get("domain", {}).get("dem_fine")
    prj = prj_beside(deck_path.parent / src) if src else None
    if prj is None:
        return
    for g in grids:
        dst = Path(g).with_suffix(".prj")
        if dst.exists() and dst.samefile(prj):   # re-conditioning an earlier output
            continue
        shutil.copyfile(prj, dst)


def _condition(deck_path: Path, out: str | None, name: str | None) -> int:
    """Condition a deck's fine DEM as its [terrain] table says and write the results."""
    from .grid import condition_from_config
    if deck_path.suffix.lower() != ".toml":
        raise SystemExit("segais condition needs a .toml deck with a [terrain] table")
    deck = load_toml(deck_path)
    if deck.z_fine is None:
        raise SystemExit("the deck has no dem_fine to condition")
    if not deck.terrain:
        raise SystemExit("the deck has no [terrain] table")
    res = condition_from_config(deck.z_fine, deck.dx_fine, deck.r, deck.terrain,
                                base_dir=deck_path.parent, xll=deck.xll, yll=deck.yll,
                                nodata=deck.nodata_fine)
    out_dir = Path(out) if out else deck_path.parent / deck.dirroot
    paths = res.write(out_dir, name or deck.resroot, nodata=deck.nodata_fine)
    _copy_fine_prj(deck_path, (paths["fine"], paths["delta"]))
    s = res.summary()
    for e in res.log:
        label = f" {e['name']}" if e.get("name") is not None else ""
        print(f"{e['stage']}{label}: {e.get('status', 'done')}, "
              f"cut {e['cut_volume_m3']:.1f} m3, fill {e['fill_volume_m3']:.1f} m3"
              + (f" ({e['reason']})" if e.get("reason") else ""))
    print(f"changed {s['pixels_changed']} pixels ({s['pixels_changed_pct']:.2f} %), "
          f"cut {s['cut_volume_m3']:.1f} m3, fill {s['fill_volume_m3']:.1f} m3, "
          f"{s.get('faces_raised', 0)} faces raised")
    print(f"trapped storage {s['trapped_storage_before_m3']:.1f} -> "
          f"{s['trapped_storage_after_m3']:.1f} m3; "
          f"largest storage change in one cell {s['largest_cell_storage_change_pct']:.1f} %")
    print(f"wrote {paths['fine']}, {paths['faces']}, {paths['delta']}, {paths['log']}")
    print('to use them, set in [domain]: dem_fine = "..." and face_crests = "..."')
    return 0


def _run_core(solver: str, deck, backend: str, out_dir: Path, log=None) -> dict:
    """ACC / COA / COC / COH on segais.core (written from the published methods)."""
    from .core import run_deck
    return run_deck(deck, solver, backend=backend, out_dir=out_dir, log=log)


def _note(message: str) -> None:
    """Run-time notes (backend fallbacks, solver advice) go to stderr; stdout keeps the
    one-line result."""
    print(f"note: {message}", file=sys.stderr)


def _run_dg2(solver: str, deck, backend: str, out_dir: Path) -> dict:
    """Full-SWE DG2 solvers on segais.dg2 (slope-decoupled RKDG2, from the papers):
    dg2 (uniform 2nd order), fv1dg2 (FV1/DG2 order switch), accdg2 (ACC/DG2 Froude
    switch). Cell-centred modal state, so this is a separate run path from the staggered
    core solvers. All three have a bit-identical compiled CPU kernel (the hybrids compute
    their per-cell FV1 mask in NumPy, then run the shared masked step in C++)."""
    from .dg2 import simulate_dg2, simulate_fv1dg2, simulate_accdg2
    numpy_fn = {"dg2": simulate_dg2, "fv1dg2": simulate_fv1dg2, "accdg2": simulate_accdg2}[solver]
    z = np.asarray(deck.z, dtype=np.float64)
    h0 = np.asarray(deck.h0, dtype=np.float64)
    dx = float(deck.dx)
    sim_time = float(deck.sim_time)
    dt_max = float(deck.initial_tstep) if deck.initial_tstep > 0 else 5.0
    which = "numpy"
    t0 = time.perf_counter()
    # All three have a bit-identical compiled kernel. --backend cpu requires it (raises if
    # no compiler); auto uses it when it builds and falls back to NumPy otherwise.
    if backend in ("cpu", "auto"):
        try:
            from .dg2 import cpu as _cpu
            cpu_fn = {"dg2": _cpu.simulate_dg2_cpu, "fv1dg2": _cpu.simulate_fv1dg2_cpu,
                      "accdg2": _cpu.simulate_accdg2_cpu}[solver]
            U, bed, st = cpu_fn(z, h0, dx, sim_time, dt_max=dt_max)
            which = "cpu"
        except Exception:
            if backend == "cpu":
                raise
            U, bed, st = numpy_fn(z, h0, dx, sim_time, dt_max=dt_max)
    else:
        U, bed, st = numpy_fn(z, h0, dx, sim_time, dt_max=dt_max)
    wall = time.perf_counter() - t0
    valid = deck.valid
    from .dg2.scheme2d import _vel
    u = _vel(U.h0, U.qx0); v = _vel(U.h0, U.qy0)
    speed = np.sqrt(u * u + v * v)
    stats = {
        "solver": solver,
        "backend": which,
        "steps": st["steps"],
        "sim_time_s": st["t_end"],
        "wall_s": wall,
        "initial_volume_m3": st["vol0"],
        "final_volume_m3": st["vol1"],
        "mass_error_m3": st["mass_err"],
        "max_depth_m": st["max_depth"],
        "max_speed_m_s": float(np.max(speed)),
        "z_units": deck.z_units,
        "xy_units": deck.xy_units,
    }
    if "mean_active_frac" in st:
        stats["mean_dg2_active_frac"] = st["mean_active_frac"]
    if out_dir is not None:
        from .asc import write_asc as _write_asc, NODATA
        out_dir.mkdir(parents=True, exist_ok=True)
        root = str(out_dir / deck.resroot)
        _write_asc(root + ".max", np.where(valid, U.h0, NODATA), deck.xll, deck.yll, dx)
        _write_asc(root + ".maxVc", np.where(valid, speed, NODATA), deck.xll, deck.yll, dx)
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="segais", description="Segais flood solvers")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a deck")
    run.add_argument("deck", help=".par or .toml file")
    run.add_argument("--solver", default="acc",
                     choices=["acc", "nit", "coc", "coa", "coh", "hyb",
                              "dg2", "fv1dg2", "accdg2"],
                     help="acc (default, local inertial), nit (subgrid), coc (with a "
                          "depth-damped convective term; for dam breaks on a flat wet bed), "
                          "coa and coh (adaptive theta; experimental), hyb (Froude-switched "
                          "convection; experimental), dg2 (full-SWE 2nd-order RKDG2), fv1dg2 "
                          "(FV1/DG2 order switch), accdg2 (ACC/DG2 Froude switch; all three "
                          "experimental, NumPy only)")
    run.add_argument("--path", action="store_true",
                     help="NIT only: 4-connected flood-fill face depths on NumPy (a slow "
                          "cross-check; same result as the default face rule)")
    run.add_argument("--face-rule", default="slope",
                     choices=["slope", "subedge", "sill", "strip", "strip_lin"],
                     help="NIT only: slope (default: subedge with the face level lowered by half "
                          "the fall between the two cells), subedge (each sub-edge wets on its own "
                          "at the higher surface; the rule before 2026-12-04) or sill (face shut "
                          "until a surface tops its highest sub-edge; the rule before 2026-12-03)")
    run.add_argument("--nit-friction", default="compound", choices=["compound", "mean"],
                     help="NIT only: compound (default, summed sub-edge conveyance) or mean "
                          "(Manning on the mean face depth; the old rule)")
    run.add_argument("--no-auto-crests", action="store_true",
                     help="NIT: do not move barriers hidden inside coarse cells onto faces")
    run.add_argument("--crest-min-height", type=float,
                     help="NIT: height a hidden barrier must stand above both opposite faces "
                          "to be moved onto a face (default 0.15 m)")
    run.add_argument("--froude-max", type=float,
                     help="NIT: cap each face |q| at froude_max * h * sqrt(g*h_w) "
                          "(0 = off, 1.0 recommended for storm / shallow-flow decks)")
    run.add_argument("--thin-cap", type=float,
                     help="NIT (experimental): cap sub-edge depths on downhill faces at the "
                          "upstream cell's mean wet depth while it is below this (m); 0 = off")
    run.add_argument("--thin-slope", type=float,
                     help="NIT (experimental): with --thin-cap, cap only faces whose mean-bed "
                          "slope is at least this (0 = every downhill face)")
    run.add_argument("--fric-seed", action="store_true",
                     help="NIT (experimental): start a newly wet face's friction from the "
                          "steady Manning flux")
    run.add_argument("--slope-gate", type=float, nargs=2, metavar=("S_LO", "S_HI"),
                     help="NIT: scale the slope rule's drop by bed slope, 0 below S_LO, 1 "
                          "above S_HI (default 0.002 0.005)")
    run.add_argument("--no-slope-gate", action="store_true",
                     help="NIT: plain slope rule, full drop on every face")
    run.add_argument("--theta-min", type=float,
                     help="NIT: adaptive upwind theta blend, theta clipped to [theta_min, 1] "
                          "(default 0.7; 0 = off)")
    run.add_argument("--no-sinuosity", action="store_true",
                     help="NIT: do not raise channel roughness by the sinuosity the coarse "
                          "cells cannot draw")
    run.add_argument("--backend", default="auto",
                     choices=["auto", "numpy", "cpu"],
                     help="auto (compiled CPU when it builds, else NumPy), numpy or cpu")
    run.add_argument("--theta", type=float,
                     help="weighting factor for acc/coc (default 0.7; 1 = no weighting)")
    run.add_argument("--sim-time", type=float)
    run.add_argument("--cfl", type=float)
    run.add_argument("--initial-tstep", type=float)
    run.add_argument("--roughness", type=float,
                     help="uniform Manning n for every cell; replaces the deck's roughness "
                          "value and its roughness grid (.par and .toml alike)")
    run.add_argument("--arrival-depth", type=float)
    run.add_argument("--saveint", type=float)
    run.add_argument("--out-dir",
                     help="write the results here instead of the deck's dirroot (the only way "
                          "to write outside the deck's folder: a deck file cannot)")

    cond = sub.add_parser("condition",
                          help="condition a deck's fine DEM for the sub-grid tables")
    cond.add_argument("deck", help=".toml deck with dem_fine and a [terrain] table")
    cond.add_argument("--out", help="output folder (default: the deck's dirroot)")
    cond.add_argument("--name", help="output file stem (default: the deck's resroot)")

    args = p.parse_args(argv)
    if args.cmd == "condition":
        return _condition(Path(args.deck), args.out, args.name)
    if args.cmd == "run":
        overrides = {
            k: v for k, v in {
                "sim_time": args.sim_time,
                "cfl": args.cfl,
                "initial_tstep": args.initial_tstep,
                "roughness": args.roughness,
                "arrival_depth": args.arrival_depth,
                "saveint": args.saveint,
            }.items() if v is not None
        }
        deck_path = Path(args.deck)
        if deck_path.suffix.lower() == ".toml":
            deck = load_toml(deck_path, overrides or None)
        else:
            deck = _apply_deck_overrides(load_par(deck_path), overrides)
        if args.theta is not None:
            deck.theta = float(args.theta)
        out_dir = Path(args.out_dir) if args.out_dir else deck_path.parent / deck.dirroot

        if args.no_auto_crests:
            deck.auto_crests = False
        if args.no_sinuosity:
            deck.sinuosity = False
        if args.crest_min_height is not None:
            deck.crest_min_height = float(args.crest_min_height)
        if args.froude_max is not None:
            deck.froude_max = float(args.froude_max)
        if args.thin_cap is not None:
            deck.thin_cap = float(args.thin_cap)
        if args.thin_slope is not None:
            deck.thin_slope = float(args.thin_slope)
        if args.fric_seed:
            deck.fric_seed = True
        if args.slope_gate is not None:
            deck.slope_gate = (float(args.slope_gate[0]), float(args.slope_gate[1]))
        if args.no_slope_gate:
            deck.slope_gate = None
        if args.theta_min is not None:
            deck.theta_min = float(args.theta_min)
        if args.solver == "nit":
            stats = _run_nit_ref(
                deck, path=args.path, backend=args.backend, out_dir=out_dir,
                face_rule=args.face_rule, friction=args.nit_friction, log=_note,
            )
            stats.setdefault("z_units", deck.z_units)
            stats.setdefault("xy_units", deck.xy_units)
            _write_stats(out_dir, deck.resroot, stats)
        elif args.solver in ("dg2", "fv1dg2", "accdg2"):
            stats = _run_dg2(args.solver, deck, args.backend, out_dir)
            _write_stats(out_dir, deck.resroot, stats)
        else:
            stats = _run_core(args.solver, deck, args.backend, out_dir, log=_note)
            verdict = (stats.get("lia_check") or {}).get("verdict")
            if verdict and verdict != "ok":
                print(f"note: {verdict}: " + "; ".join(stats["lia_check"].get("reasons", [])),
                      file=sys.stderr)

        print(f"finished: {stats.get('steps', '?')} steps, "
              f"wall {stats.get('wall_s', 0):.1f} s, "
              f"mass_error {stats.get('mass_error_m3', 0):.3g} m3"
              + (f", max depth {stats['max_depth_m']:.3f} m" if "max_depth_m" in stats else "")
              + (f", backend {stats.get('backend')}" if stats.get("backend") else ""),
              file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
