"""Segais command-line interface.

    segais run deck.par
    segais run deck.toml --sim-time 86400 --cfl 0.4
"""
import argparse
from pathlib import Path

from .loaders.par import load_par
from .loaders.toml import load_toml


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="segais", description="Segais hybrid flood solver")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a deck")
    run.add_argument("deck", help=".par or .toml file")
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
        if deck_path.suffix.lower() == ".toml":
            deck = load_toml(deck_path, overrides or None)
        else:
            deck = load_par(deck_path)
            # .par path ignores most overrides for now; TOML is the primary surface
        print(f"loaded {deck_path.name}: {deck.z.shape[1]}x{deck.z.shape[0]} "
              f"dx={deck.dx} sim_time={deck.sim_time} sources={len(deck.sources)} "
              f"free={sorted(deck.free)}")
        # kernel entry point goes here:
        # from .kernel import run_deck
        # run_deck(deck)
        print("(kernel not yet wired — drop compiled hybrid into segais/kernel/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
