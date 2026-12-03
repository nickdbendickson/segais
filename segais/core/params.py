"""Constants and the solver table for the local-inertial core.

Every constant the step uses lives here. The C++ build receives them through
`Config` (see cpu.py), so the two builds can never disagree on a value.
"""
from dataclasses import dataclass

G = 9.81            # gravity (m/s^2)
H_DRY = 1e-3        # a face with flow depth at or below this carries no flow (m)
H_MAX = 10.0        # cap on the flow depth used in friction and pressure (m)
H_VEL = 0.01        # faces thinner than this add no velocity to dt or maxVc (m)
H_RAMP = 0.05       # COC/COH convective depth ramp (m)
FR_LOW = 0.25       # HYB Froude ramp: no convection below this
FR_HIGH = 0.75      # HYB Froude ramp: full convection above this
CONV_CAP = 0.5      # |dt*C| <= CONV_CAP * |q_w|
CFL_MAX = 0.7       # alpha = min(deck cfl, CFL_MAX)
THETA_DEFAULT = 0.7
CBRT_ITERS = 4      # Newton iterations for the cube root in hf^(7/3) (see README)
NODATA = -9999.0

# section 9 applicability diagnostics (read-only, never change the solution)
H_CHECK = 0.1          # section 9 diagnostics look only at water deeper than this (m); cpu.cpp H_CHECK must match
FR_CHECK = 0.5          # Froude number above which the dropped advection term matters
FR_AREA_FRAC = 0.05     # verdict: Fr > FR_CHECK on more than this share of the wetted area
HEAD_RISE_MAX = 0.1     # verdict: total-head rise along the flow above this (m)
S_MIN = 1e-4            # floor on the bed slope for a point inflow's normal depth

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


SOLVERS: dict[str, Solver] = {
    "acc": Solver("acc", THETA_FIXED, RAMP_NONE,
                  "local inertial, fixed theta [B10, A12]"),
    "coa": Solver("coa", THETA_ADAPTIVE, RAMP_NONE,
                  "local inertial, adaptive theta [S20]"),
    "coc": Solver("coc", THETA_FIXED, RAMP_DEPTH,
                  "fixed theta + upwind convection, depth ramp"),
    "coh": Solver("coh", THETA_ADAPTIVE, RAMP_DEPTH,
                  "adaptive theta + upwind convection, depth ramp"),
    "hyb": Solver("hyb", THETA_FIXED, RAMP_FROUDE,
                  "fixed theta + upwind convection, Froude ramp"),
}


def get_solver(name: str) -> Solver:
    try:
        return SOLVERS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown solver '{name}' (choose from {sorted(SOLVERS)})") from None
