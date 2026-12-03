"""Segais CO solvers: COA, COC and COH.

These are Boann's local-inertial (ACC) engine with its three CO face switches, copied
unchanged from Boann 8.3.8 (DWR_Plugins 6e19bb55, DamSafety_Core/boann/hydro), the last
Boann release that carried them. Boann 8.4.0 removed them from Boann.

    COA  Sridharan adaptive-theta local inertial        (Params.adaptive = 1)
    COC  depth-ramped upwind convective term             (Params.convective = 1)
    COH  both together                                   (Params.hybrid = 1)
    ACC  all three switches off (the reference the CO solvers are compared against)

Nothing here imports from outside this folder.
"""
from .engine import EngineError, Cancelled  # noqa: F401
from . import engine as _acc
from . import engine_coa, engine_coc, engine_coh

SOLVERS = {
    "acc": _acc.run_par,
    "coa": engine_coa.run_par,
    "coc": engine_coc.run_par,
    "coh": engine_coh.run_par,
}

NAMES = {
    "acc": _acc.NAME,
    "coa": engine_coa.NAME,
    "coc": engine_coc.NAME,
    "coh": engine_coh.NAME,
}


def run_par(par_path, solver="coa", **kw):
    """Run a LISFLOOD-FP .par deck with one CO solver. kw go to the ACC engine's run_par
    (backend='auto'|'cpu'|'metal'|'opencl', log=..., progress=..., cancel=...)."""
    try:
        fn = SOLVERS[solver.lower()]
    except KeyError:
        raise ValueError(f"unknown CO solver '{solver}' (one of {sorted(SOLVERS)})")
    return fn(par_path, **kw)
