"""Full shallow-water DG2 core for segais (slope-decoupled RKDG2).

A second-order Runge-Kutta discontinuous Galerkin solver of the 2D shallow water
equations, in the slope-decoupled modal form of Kesserwani, Ayog & Bau (2018) and
LISFLOOD-FP 8.0 (Shaw et al. 2021). Written from the published methods; see
tools/rkdg2_spec.md for the equation-by-equation specification.

Unlike segais.core (local inertial, staggered h/qx/qy), this carries the full SWE
with momentum, on a cell-centred modal state of 3 coefficients per variable
(average + x-slope + y-slope). It is the foundation the FV1/DG2 and ACC/DG2 hybrids
build on: FV1 is this scheme with the slope modes held at zero.
"""
from .scheme2d import DG2State, Bed, simulate_dg2, step_dg2
from .hybrid import simulate_fv1dg2, simulate_accdg2
from .lts import simulate_dg2_lts, step_dg2_lts

__all__ = ["DG2State", "Bed", "simulate_dg2", "step_dg2",
           "simulate_fv1dg2", "simulate_accdg2",
           "simulate_dg2_lts", "step_dg2_lts"]
