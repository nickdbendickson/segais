"""Segais command-line interface.

    segais run deck.par
    segais run deck.toml --sim-time 86400 --cfl 0.4
"""
import argparse
import tempfile
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="segais", description="Segais hybrid flood solver")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a deck")
    run.add_argument("deck", help=".par or .toml file")
    run.add_argument("--backend", default="numpy",
                     choices=["numpy", "auto", "cpu", "metal"],
                     help="numpy (reference) or compiled backend")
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
        from .kernel.engine_hyb import run_par

        if deck_path.suffix.lower() == ".toml":
            deck = load_toml(deck_path, overrides or None)
            with tempfile.TemporaryDirectory() as td:
                par_path = _toml_to_par(deck, Path(td))
                stats = run_par(str(par_path), backend=args.backend)
        else:
            # strict .par path; overrides not applied yet
            stats = run_par(str(deck_path), backend=args.backend)

        print(f"finished: {stats.get('steps', '?')} steps, "
              f"wall {stats.get('wall_s', 0):.1f} s, "
              f"mass_error {stats.get('mass_error_m3', 0):.3g} m3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
