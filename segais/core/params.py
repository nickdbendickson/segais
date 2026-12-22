"""Constants and the solver table for the local-inertial core.

Every constant the step uses lives here. The C++ build receives them through
`Config` (see cpu.py), so the two builds can never disagree on a value.
"""
import math
import warnings
from dataclasses import dataclass

G = 9.81            # gravity (m/s^2)
H_DRY = 1e-3        # a face with flow depth at or below this carries no flow (m)
H_MAX = 10.0        # cap on the flow depth used in friction and pressure (m)
H_VEL = 0.01        # faces thinner than this add no velocity to dt or maxVc (m)
H_RAMP = 0.05       # COC/COH convective depth ramp (m)
FR_LOW = 0.25       # HYB Froude ramp: convection off below this face Froude number
FR_HIGH = 0.75      # HYB Froude ramp: convection at full strength at/above this
CONV_CAP = 0.5      # |dt*C| <= CONV_CAP * |q_w|
CFL_MAX = 0.7       # alpha = min(deck cfl, CFL_MAX)
THETA_DEFAULT = 0.7
CBRT_ITERS = 4      # Newton iterations for the cube root in hf^(7/3) (see README)
NODATA = -9999.0

# Section 9b applicability criteria of Cozzolino et al. (2019) [C19]. Read-only: they never
# change the solution. H_CHECK and DROP_RATIO are also used by cpu.cpp, which receives them
# through cpu.Config (fields h_check, drop_ratio), so the two builds always agree.
H_CHECK = 0.1           # faces/cells are checked only where the upstream depth exceeds this (m)
H_LIM = 0.02            # [C19] Sec. 7.1: largest acceptable front-shock height (m), Eqs. 19-20
REL_HEAD_MAX = 0.05     # [C19] Sec. 7.2: largest acceptable |dH/h1| (Eq. 60)
REL_HEAD_PCT = 95.0     # ...judged at this percentile over checked faces (each face's max over time)
SUPERCRITICAL_PCT_MAX = 5.0  # largest acceptable share of checked faces that went supercritical (%)
DROP_RATIO = 1.56       # [C19] Sec. 7.2 (Eq. 44, F = F_w): no solution when z1 - z2 > 1.56 h1

# theta modes
THETA_FIXED = 0
THETA_ADAPTIVE = 1
# convective ramps
RAMP_NONE = 0
RAMP_DEPTH = 1
RAMP_FROUDE = 2


@dataclass(frozen=True)
class Solver:
    name: str
    theta_mode: int
    ramp: int
    description: str
    experimental: bool = False


SOLVERS: dict[str, Solver] = {
    "acc": Solver("acc", THETA_FIXED, RAMP_NONE,
                  "local inertial, fixed theta [B10, A12]"),
    "coa": Solver("coa", THETA_ADAPTIVE, RAMP_NONE,
                  "local inertial, adaptive theta [S20] (experimental)", experimental=True),
    "coc": Solver("coc", THETA_FIXED, RAMP_DEPTH,
                  "fixed theta + upwind convection, depth ramp"),
    "coh": Solver("coh", THETA_ADAPTIVE, RAMP_DEPTH,
                  "adaptive theta + upwind convection, depth ramp (experimental)", experimental=True),
    "hyb": Solver("hyb", THETA_FIXED, RAMP_FROUDE,
                  "local inertial + Froude-switched convection [A12] (experimental)",
                  experimental=True),
}


def resolve_cfl(cfl) -> float:
    """The Courant number a run uses, for every solver (ACC, COC, COA, COH and NIT).

    It must be a positive number; above CFL_MAX it is lowered to CFL_MAX with a warning.
    """
    c = float(cfl)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"cfl must be > 0, got {cfl}")
    if c > CFL_MAX:
        warnings.warn(f"cfl {c:g} is above the stability limit {CFL_MAX:g}; using {CFL_MAX:g}",
                      stacklevel=2)
        return CFL_MAX
    return c


def get_solver(name: str) -> Solver:
    try:
        return SOLVERS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown solver '{name}' (choose from {sorted(SOLVERS)})") from None
