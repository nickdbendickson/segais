"""Segais command-line interface.

    segais run deck.par
    segais run deck.toml --sim-time 86400 --cfl 0.4
    segais run deck.par --solver nit
    segais run deck.par --solver nit --backend cpu
    segais run deck.toml --solver nit --path
    segais run deck.par --solver coa     (or coc, coh, acc)
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .loaders.par import load_par
from .loaders.toml import load_toml


def _toml_to_par(deck, td: Path) -> Path:
    """Write a minimal .par + DEM so engine_hyb.run_par can consume a TOML deck."""
    dem_path = td / "dem.asc"
    from .kernel.deckio import _write_asc
    _write_asc(str(dem_path), deck.z, deck.xll, deck.yll, deck.dx)
    par_path = td / "run.par"
    lines = [
        f"demfile {dem_path.name}",
        f"fpfric {float(deck.n.flat[0])}",
        f"sim_time {deck.sim_time}",
        f"initial_tstep {deck.initial_tstep}",
        f"cfl {deck.cfl}",
        f"inittm_depth {deck.arr_depth}",
        f"dirroot {deck.dirroot}",
        f"resroot {deck.resroot}",
    ]
    if deck.physicalinflow:
        lines.append("physicalinflow")
    if not deck.fric2d:
        lines.append("1dfriction")
    par_path.write_text("\n".join(lines) + "\n")
    return par_path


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
                 out_dir: Path | None = None):
    """NIT reference path. Uses fine DEM + r when present; otherwise r=1.

    path=True selects the 4-connected flood-fill face area (NumPy only).
    backend "auto" or "cpu" uses the compiled OpenMP kernel (higher-sill only).
    Point sources come from the deck (.bci / .bdy). The step is
    cfl * dx / max(sqrt(gh), face speed), held to the next hydrograph time.
    Writes <resroot>.max (depth) and <resroot>.maxVc (faster-face speed).
    """
    from .kernel.nit_tables import build_tables, cell_volume
    from .kernel.engine_nit_ref import (
        nit_step, add_source_volume, depth_from_eta, cell_speed, suggest_dt,
    )
    from .kernel.deckio import _write_asc, NODATA

    if deck.z_fine is not None and deck.r > 1:
        tables = build_tables(deck.z_fine, r=deck.r, dx_fine=deck.dx_fine)
        eta = deck.z + (deck.h0 if deck.h0 is not None else 0.0)
    else:
        tables = build_tables(deck.z, r=1, dx_fine=deck.dx)
        eta = deck.z + (deck.h0 if deck.h0 is not None else 0.0)

    eta = np.array(eta, dtype=np.float64, copy=True)
    n_field = np.asarray(deck.n, float)
    if n_field.shape != eta.shape:
        raise ValueError(
            f"roughness shape {n_field.shape} does not match the coarse grid {eta.shape}"
        )
    ny, nx = eta.shape
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    h = depth_from_eta(eta, tables)
    h_max = h.copy()
    vel_max = np.zeros_like(h)
    use_cpu = backend in ("cpu", "auto") and not path
    cpu_note = None
    if use_cpu:
        try:
            from .kernel.nit_backend import nit_step_cpu
        except Exception as e:
            if backend == "cpu":
                raise
            use_cpu = False
            cpu_note = str(e)
    V0 = float(np.sum(cell_volume(eta, tables)))
    vol_in = 0.0
    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    dt_max = float(dt if dt is not None else deck.initial_tstep)
    if not dt_max > 0.0:
        raise ValueError(f"initial_tstep must be positive (got {dt_max})")
    cfl = float(deck.cfl if deck.cfl > 0.0 else 0.7)
    last_dt = dt_max
    min_dt = dt_max
    while t < deck.sim_time - 1e-12:
        step = suggest_dt(eta, qx, qy, tables, cfl, dt_max, t, deck.sources)
        step = min(step, deck.sim_time - t)
        if deck.physicalinflow and deck.sources:
            vol_in += add_source_volume(eta, tables, deck.sources, t, step)
        try:
            if use_cpu:
                eta, qx, qy = nit_step_cpu(eta, qx, qy, tables, step, n=n_field)
            else:
                eta, qx, qy = nit_step(eta, qx, qy, tables, step, n=n_field, path=path)
        except Exception as e:
            if backend != "auto" or not use_cpu:
                raise
            use_cpu = False
            cpu_note = str(e)
            eta, qx, qy = nit_step(eta, qx, qy, tables, step, n=n_field, path=path)
        if (not deck.physicalinflow) and deck.sources:
            vol_in += add_source_volume(eta, tables, deck.sources, t, step)
        h = depth_from_eta(eta, tables)
        h_max = np.maximum(h_max, h)
        vel_max = np.maximum(vel_max, cell_speed(eta, qx, qy, tables))
        t += step
        steps += 1
        last_dt = step
        min_dt = min(min_dt, step)
    wall = time.perf_counter() - t0
    V1 = float(np.sum(cell_volume(eta, tables)))
    valid = deck.valid if deck.valid is not None else np.ones(eta.shape, dtype=bool)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        root = str(out_dir / deck.resroot)
        _write_asc(root + ".max", np.where(valid, h_max, NODATA), deck.xll, deck.yll, deck.dx)
        _write_asc(root + ".maxVc", np.where(valid, vel_max, NODATA), deck.xll, deck.yll, deck.dx)
    which = "cpu" if use_cpu else "numpy"
    stats = {
        "steps": steps,
        "wall_s": wall,
        "mass_error_m3": V1 - V0 - vol_in,
        "final_volume": V1,
        "vol_in_m3": vol_in,
        "max_depth_m": float(np.nanmax(h_max)) if h_max.size else 0.0,
        "max_velocity_mps": float(np.nanmax(vel_max)) if vel_max.size else 0.0,
        "min_dt_s": min_dt if steps else None,
        "last_dt_s": last_dt if steps else None,
        "t_end_s": t,
        "backend": which,
        "solver": "nit",
    }
    if cpu_note and which == "numpy" and backend == "auto":
        stats["backend_note"] = cpu_note
    return stats


def _run_co(solver: str, deck_path: Path, overrides: dict, backend: str) -> dict:
    """COA / COC / COH / ACC from segais.co. A .toml deck goes through _toml_to_par first."""
    from .co import run_par as co_run_par
    from .kernel.deckio import read_par
    if backend == "numpy":
        raise SystemExit("the CO solvers have no NumPy path; use --backend auto, cpu, metal or opencl")
    if deck_path.suffix.lower() == ".toml":
        deck = load_toml(deck_path, overrides or None)
        out_dir = deck_path.parent / deck.dirroot
        with tempfile.TemporaryDirectory() as td:
            par_path = _toml_to_par(deck, Path(td))
            stats = co_run_par(str(par_path), solver=solver, backend=backend, log=print)
        _write_stats(out_dir, deck.resroot, stats)
        return stats
    if overrides:
        raise SystemExit("--sim-time/--cfl/... overrides are applied to .toml decks only for "
                         "the CO solvers; edit the .par instead")
    stats = co_run_par(str(deck_path), solver=solver, backend=backend, log=print)
    par = read_par(str(deck_path))
    d, r = par.get("dirroot"), par.get("resroot")
    out_dir = deck_path.parent / (d if isinstance(d, str) else "results")
    _write_stats(out_dir, (r if isinstance(r, str) else "run").split()[0], stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="segais", description="Segais hybrid flood solver")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a deck")
    run.add_argument("deck", help=".par or .toml file")
    run.add_argument("--solver", default="hyb",
                     choices=["hyb", "nit", "coa", "coc", "coh", "acc"],
                     help="hyb (default), nit (Nithila subgrid reference), "
                          "coa/coc/coh (Boann 8.3.8 CO solvers) or acc (their reference)")
    run.add_argument("--path", action="store_true",
                     help="NIT only: use 4-connected flood-fill for face area")
    run.add_argument("--backend", default="auto",
                     choices=["auto", "numpy", "cpu", "metal", "opencl"],
                     help="auto (compiled CPU when it builds), numpy, cpu, or metal")
    run.add_argument("--sim-time", type=float)
    run.add_argument("--cfl", type=float)
    run.add_argument("--initial-tstep", type=float)
    run.add_argument("--roughness", type=float)
    run.add_argument("--arrival-depth", type=float)
    run.add_argument("--saveint", type=float)

    args = p.parse_args(argv)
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

        if args.solver == "nit":
            if deck_path.suffix.lower() == ".toml":
                deck = load_toml(deck_path, overrides or None)
            else:
                deck = _apply_deck_overrides(load_par(deck_path), overrides)
            out_dir = deck_path.parent / deck.dirroot
            stats = _run_nit_ref(
                deck, path=args.path, backend=args.backend, out_dir=out_dir,
            )
            _write_stats(out_dir, deck.resroot, stats)
        elif args.solver in ("coa", "coc", "coh", "acc"):
            stats = _run_co(args.solver, deck_path, overrides, args.backend)
        else:
            from .kernel.engine_hyb import run_par
            from .kernel.deckio import read_par
            if deck_path.suffix.lower() == ".toml":
                deck = load_toml(deck_path, overrides or None)
                with tempfile.TemporaryDirectory() as td:
                    par_path = _toml_to_par(deck, Path(td))
                    stats = run_par(str(par_path), backend=args.backend)
                _write_stats(deck_path.parent / deck.dirroot, deck.resroot, stats)
            else:
                stats = run_par(str(deck_path), backend=args.backend)
                par = read_par(str(deck_path))
                d = par.get("dirroot")
                r = par.get("resroot")
                out_dir = deck_path.parent / (d if isinstance(d, str) else "results")
                resroot = r if isinstance(r, str) else "run"
                _write_stats(out_dir, resroot.split()[0], stats)

        print(f"finished: {stats.get('steps', '?')} steps, "
              f"wall {stats.get('wall_s', 0):.1f} s, "
              f"mass_error {stats.get('mass_error_m3', 0):.3g} m3"
              + (f", max depth {stats['max_depth_m']:.3f} m" if "max_depth_m" in stats else "")
              + (f", backend {stats.get('backend')}" if stats.get("backend") else ""),
              file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
