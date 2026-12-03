"""Boann COA: local-inertial with Sridharan-style adaptive weighting factor θ.

run_par asks the shared ACC engine to set Params.adaptive = 1. mf_face then sets
θ = max(0, 1 - min(|u|, sqrt(g*hf)) * dt / dx). With the flag at 0 the face update
is ACC, so this module is the only thing that turns the switch on.
"""
from . import engine as acc_engine

NAME = "Boann COA (Sridharan adaptive-θ local inertial)"
VERSION = "0.6.0"

def run_par(par_path, **kw):
    kw["adaptive"] = 1
    return acc_engine.run_par(par_path, **kw)
