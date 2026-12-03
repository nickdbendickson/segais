"""Segais command-line interface.

    segais run deck.par
    segais run deck.toml --sim-time 86400 --cfl 0.4
    segais run deck.toml --solver nit
    segais run deck.toml --solver nit --backend cpu
    segais run deck.toml --solver nit --path
"""
import argparse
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


def _run_nit_ref(deck, dt: float | None = None, path: bool = False, backend: str = "numpy"):
    """NIT reference path. Uses fine DEM + r when present; otherwise r=1.

    path=True selects the 4-connected flood-fill face area.
    backend="cpu" uses the compiled OpenMP kernel (higher-sill only).
    Deck roughness and point sources are applied. Mass error is
    V_final - V_initial - volume added by sources.
    """
    from .kernel.nit_tables import build_tables, cell_volume
    from .kernel.engine_nit_ref import nit_step, add_source_volume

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
    dt = dt or min(deck.initial_tstep, 1.0)
    use_cpu = backend == "cpu" and not path
    if use_cpu:
        from .kernel.nit_backend import nit_step_cpu
    V0 = float(np.sum(cell_volume(eta, tables)))
    vol_in = 0.0
    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    while t < deck.sim_time - 1e-12:
        step = min(dt, deck.sim_time - t)
        if deck.physicalinflow and deck.sources:
            vol_in += add_source_volume(eta, tables, deck.sources, t, step)
        if use_cpu:
            eta, qx, qy = nit_step_cpu(eta, qx, qy, tables, step, n=n_field)
        else:
            eta, qx, qy = nit_step(eta, qx, qy, tables, step, n=n_field, path=path)
        if (not deck.physicalinflow) and deck.sources:
            vol_in += add_source_volume(eta, tables, deck.sources, t, step)
        t += step
        steps += 1
        if steps > 100000:
            break
    wall = time.perf_counter() - t0
    V1 = float(np.sum(cell_volume(eta, tables)))
    return {
        "steps": steps,
        "wall_s": wall,
        "mass_error_m3": V1 - V0 - vol_in,
        "final_volume": V1,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="segais", description="Segais hybrid flood solver")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a deck")
    run.add_argument("deck", help=".par or .toml file")
    run.add_argument("--solver", default="hyb",
                     choices=["hyb", "nit"],
                     help="hyb (default) or nit (Nithila subgrid reference)")
    run.add_argument("--path", action="store_true",
                     help="NIT only: use 4-connected flood-fill for face area")
    run.add_argument("--backend", default="numpy",
                     choices=["numpy", "auto", "cpu", "metal"],
                     help="numpy (reference) or cpu (compiled NIT / HYB)")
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
                deck = load_par(deck_path)
            stats = _run_nit_ref(deck, path=args.path, backend=args.backend)
        else:
            from .kernel.engine_hyb import run_par
            if deck_path.suffix.lower() == ".toml":
                deck = load_toml(deck_path, overrides or None)
                with tempfile.TemporaryDirectory() as td:
                    par_path = _toml_to_par(deck, Path(td))
                    stats = run_par(str(par_path), backend=args.backend)
            else:
                stats = run_par(str(deck_path), backend=args.backend)

        print(f"finished: {stats.get('steps', '?')} steps, "
              f"wall {stats.get('wall_s', 0):.1f} s, "
              f"mass_error {stats.get('mass_error_m3', 0):.3g} m3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
