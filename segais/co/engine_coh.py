"""Boann COH: Sridharan adaptive θ and the damped convective term together.

run_par asks the shared ACC engine to set Params.hybrid = 1 (and both switches
that mf_face reads). ACC leaves them at 0.
"""
from . import engine as acc_engine

NAME = "Boann COH (hybrid adaptive-θ + damped convective)"
VERSION = "0.3.1"

def run_par(par_path, **kw):
    kw["hybrid"] = 1
    return acc_engine.run_par(par_path, **kw)
