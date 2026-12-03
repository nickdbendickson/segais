"""Boann COC: local-inertial plus a depth-ramped first-order upwind convective term.

run_par asks the shared ACC engine to set Params.convective = 1. The term is
implicit upwind: (q + cx q_up - P) / (1 + cx + friction), cx = damp |u| dt / dx,
damp = min(1, hf / 0.05), q_up the upstream face by the sign of u. ACC leaves
the flag at 0.
"""
from . import engine as acc_engine

NAME = "Boann COC (partial / damped convective inertia)"
VERSION = "0.3.1"

def run_par(par_path, **kw):
    kw["convective"] = 1
    return acc_engine.run_par(par_path, **kw)
