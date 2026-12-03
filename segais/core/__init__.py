"""Segais local-inertial core: ACC, COA, COC, COH and HYB on one staggered grid.

    from segais.core import run_deck, SOLVERS
    stats = run_deck(deck, "coh", backend="auto", out_dir=Path("out"))

See README.md in this directory for the method and its references.
"""
from .params import SOLVERS
from .run import run_deck, simulate

__all__ = ["SOLVERS", "run_deck", "simulate"]
