"""Segais command-line interface.

    segais run deck.par
    segais run deck.toml --sim-time 86400 --cfl 0.4
    segais run deck.toml --solver nit
    segais run deck.toml --solver nit --backend cpu
    segais run deck.toml --solver nit --path
"""
import argparse
import tempfile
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
    """
    from .kernel.nit_tables import build_tables, cell_volume
    from .kernel.engine_nit_ref import nit_step

    if deck.z_fine is not None and deck.r > 1:
        tables = build_tables(deck.z_fine, r=deck.r, dx_fine=deck.dx_fine)
        eta = deck.z + (deck.h0 if deck.h0 is not None else 0.0)
    else:
        tables = build_tables(deck.z, r=1, dx_fine=deck.dx)
        eta = deck.z + (deck.h0 if deck.h0 is not None else 0.0)

    ny, nx = eta.shape
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    dt = dt or min(deck.initial_tstep, 1.0)
    use_cpu = backend == "cpu" and not path
    if use_cpu:
        from .kernel.nit_backend import nit_step_cpu
    t = 0.0
    steps = 0
    while t < deck.sim_time:
        if use_cpu:
            eta, qx, qy = nit_step_cpu(eta, qx, qy, tables, dt)
        else:
            eta, qx, qy = nit_step(eta, qx, qy, tables, dt, path=path)
        t += dt
        steps += 1
        if steps > 100000:
            break
    V = float(np.sum(cell_volume(eta, tables)))
    return {"steps": steps, "wall_s": 0.0, "mass_error_m3": 0.0, "final_volume": V}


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
    run.add_argument("--backend", default="auto",
                     choices=["numpy", "auto", "cpu", "metal"],
                     help="auto (default): compiled CPU for HYB, falling back to the "
                          "NumPy reference if the backend cannot build or load; "
                          "numpy (reference); cpu (compiled; required to use the NIT "
                          "CPU kernel); metal")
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
                    stats = run_par(str(par_path), backend=args.backend, log=print)
            else:
                stats = run_par(str(deck_path), backend=args.backend, log=print)

        print(f"finished: {stats.get('steps', '?')} steps, "
              f"wall {stats.get('wall_s', 0):.1f} s, "
              f"mass_error {stats.get('mass_error_m3', 0):.3g} m3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
