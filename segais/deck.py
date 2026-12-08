"""Unified deck object consumed by the Segais solvers."""
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Series:
    """Time series for a point source (m2/s per unit width)."""
    times: np.ndarray
    values: np.ndarray


@dataclass
class Deck:
    """Everything a Segais solver needs for one run.

    Both the strict .par loader and the TOML loader produce this object.
    """
    z: np.ndarray                          # DEM (m), shape (ny, nx) — coarse for NIT
    n: np.ndarray                          # Manning's n, same shape
    dx: float                              # cell size (m) — coarse for NIT
    xll: float = 0.0
    yll: float = 0.0
    nodata: float = -9999.0
    valid: np.ndarray | None = None        # bool mask; None => all finite

    # Resolved grid units. Segais solves in SI; the loaders refuse a non-metre
    # declaration and record here whether metres were declared or only assumed, so
    # the basis is stamped into every run's stats.json (a feet DEM read as metres
    # inflates depth ~3.28x and flips the ACER TM-11 hazard class).
    z_units: str = "metres"
    xy_units: str = "metres"

    sources: list[tuple[int, int, Series]] = field(default_factory=list)
    free: set[str] = field(default_factory=set)   # {"N","S","E","W"}

    sim_time: float = 0.0
    initial_tstep: float = 10.0
    cfl: float = 0.5
    theta: float | None = None             # weighting factor (acc/coc); None = 0.7
    massint: float = 0.0
    saveint: float = 0.0
    arr_depth: float = 0.0                 # inittm_depth
    physicalinflow: bool = False
    fric2d: bool = True

    dirroot: str = "results"
    resroot: str = "run"

    # optional start depth
    h0: np.ndarray | None = None

    # NIT subgrid (optional). When set, z/dx are the coarse grid and z_fine is the high-res DEM.
    z_fine: np.ndarray | None = None
    r: int = 1
    dx_fine: float = 0.0
    nodata_fine: float = -9999.0
    # minimum spill level per coarse face from SegaisGrid (-inf = none); NIT only
    crest_x: np.ndarray | None = None
    crest_y: np.ndarray | None = None
    # NIT with a fine DEM and no crests given: find barriers hidden inside coarse cells
    # (embankments, roads) and put their crossing level on the nearer face
    # (segais.grid Conditioner.auto_crests). Off: auto_crests = False.
    auto_crests: bool = True
    crest_min_height: float = 0.15         # m above both opposite faces to count
    # NIT with a fine DEM: raise each cell's Manning n by the channel sinuosity the coarse
    # grid cannot draw, to the power sinuosity_exponent (segais.grid.sinuosity). Off:
    # sinuosity = False.
    sinuosity: bool = True
    sinuosity_exponent: float = 1.5
    channel_area: float = 1.0e6            # m2 upstream to count as channel
    # NIT experimental Froude cap: cap each face |q| at froude_max * h * sqrt(g * h_w)
    # (h_w = wet area / wet width). 0 = off (default). Recommended 1.0 for storm /
    # shallow-flow decks where NIT over-speeds; leave off for clean dam-break fronts.
    froude_max: float = 0.0
    # NIT face fixes (2026-12-05); see engine_nit_ref.nit_step. theta_min: adaptive upwind
    # theta blend (Sridharan 2020), theta clipped to [theta_min, 1]; 0 = off. slope_gate
    # (S_lo, S_hi): scale the "slope" drop by bed slope (0 below S_lo, 1 above S_hi); None =
    # plain slope rule. theta 0.7 + gate (0.002, 0.005) are the DEFAULT since 2026-12-05
    # (three dam tests, kernel/README.md). Experimental, off: thin_cap (m) caps sub-edge
    # depths on downhill faces at the upstream cell's mean wet depth while it is below
    # thin_cap; fric_seed starts a newly wet face's friction from the steady Manning flux.
    thin_cap: float = 0.0
    thin_slope: float = 0.0                # thin_cap only on faces this steep (fall / dx)
    fric_seed: bool = False
    slope_gate: Any = (0.002, 0.005)       # None or (S_lo, S_hi)
    theta_min: float = 0.7
    terrain: dict = field(default_factory=dict)   # the deck's [terrain] table, if any

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.isfinite(self.z)
        if self.h0 is None:
            self.h0 = np.zeros_like(self.z)
        if self.z_fine is not None and self.dx_fine <= 0.0:
            self.dx_fine = self.dx / max(self.r, 1)
