"""Driver: Deck in, rasters and stats out (sections 3, 6, 7)."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import params as P
from . import scheme


@dataclass
class Grid:
    """Static inputs shared by both builds. No-data cells get z = 0, n = 0 (never used)."""
    z: np.ndarray
    n: np.ndarray
    valid: np.ndarray
    dx: float
    free: frozenset
    fric2d: bool
    theta: float
    theta_mode: int
    ramp: int
    n2c: np.ndarray = field(init=False)
    nf2x: np.ndarray = field(init=False)
    nf2y: np.ndarray = field(init=False)

    def __post_init__(self):
        nfx = 0.5 * (self.n[:, :-1] + self.n[:, 1:])
        nfy = 0.5 * (self.n[:-1, :] + self.n[1:, :])
        self.nf2x = nfx * nfx
        self.nf2y = nfy * nfy
        self.n2c = self.n * self.n


@dataclass
class Track:
    hmax: np.ndarray
    vmax: np.ndarray
    inittm: np.ndarray
    maxtm: np.ndarray
    arr_depth: float
    frmax: np.ndarray        # per cell: max Froude number of its faster face (section 9)
    head: np.ndarray         # [max head rise along a face in the flow direction] (section 9)
    dropx: np.ndarray        # x faces flagged as bed drops crossed by water (section 9)
    dropy: np.ndarray

    @classmethod
    def new(cls, shape, arr_depth):
        ny, nx = shape
        return cls(np.zeros(shape), np.zeros(shape), np.full(shape, P.NODATA),
                   np.full(shape, P.NODATA), float(arr_depth), np.zeros(shape), np.zeros(1),
                   np.zeros((ny, nx + 1), np.uint8), np.zeros((ny + 1, nx), np.uint8))


class NumpyBackend:
    """Vectorised NumPy reference (scheme.py)."""

    name = "numpy"
    threads = 1
    label = "numpy"

    def __init__(self, grid, h0):
        self.grid = grid
        ny, nx = grid.z.shape
        self.h = np.array(h0, dtype=np.float64)
        self.qx = np.zeros((ny, nx + 1))
        self.qy = np.zeros((ny + 1, nx))

    def step(self, dt):
        self.h, self.qx, self.qy, s = scheme.step(self.grid, self.h, self.qx, self.qy, dt)
        return s

    def observe(self, t, track):
        return scheme.observe(self.grid, self.h, self.qx, self.qy, t, track)

    def volume(self):
        return scheme.seqsum(self.h)


@dataclass
class Result:
    stats: dict
    h: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    track: Track
    valid: np.ndarray


def make_grid(deck, solver, theta=None) -> Grid:
    s = P.get_solver(solver) if isinstance(solver, str) else solver
    valid = np.asarray(deck.valid, dtype=bool) & np.isfinite(deck.z)
    z = np.where(valid, np.asarray(deck.z, dtype=np.float64), 0.0)
    n = np.where(valid, np.asarray(deck.n, dtype=np.float64), 0.0)
    if theta is None:
        theta = getattr(deck, "theta", None)
    theta = P.THETA_DEFAULT if theta is None else float(theta)
    if not 0.0 <= theta <= 1.0:
        raise ValueError(f"theta must be in [0, 1], got {theta}")
    free = frozenset(str(e).upper() for e in (deck.free or ()))
    return Grid(z=z, n=n, valid=valid, dx=float(deck.dx), free=free,
                fric2d=bool(deck.fric2d), theta=theta, theta_mode=s.theta_mode, ramp=s.ramp)


def make_backend(grid, h0, backend="auto", threads=None, log=None):
    if backend == "numpy":
        return NumpyBackend(grid, h0)
    if backend in ("cpu", "auto"):
        try:
            from .cpu import CpuBackend
            return CpuBackend(grid, h0, threads=threads, log=log)
        except Exception as e:  # no compiler: auto falls back, cpu fails loudly
            if backend == "cpu":
                raise
            if log:
                log(f"cpu build unavailable ({e}); using numpy")
            return NumpyBackend(grid, h0)
    raise ValueError(f"unknown backend '{backend}' (auto, numpy or cpu)")


def simulate(deck, solver, backend="auto", theta=None, threads=None, log=None,
             on_save=None) -> Result:
    """Run a deck and return the final state, the tracked rasters and the stats."""
    s = P.get_solver(solver)
    grid = make_grid(deck, s, theta)
    ny, nx = grid.z.shape
    dx = grid.dx
    h0 = np.where(grid.valid, np.asarray(deck.h0, dtype=np.float64), 0.0)
    h0 = np.where(h0 > 0, h0, 0.0)
    be = make_backend(grid, h0, backend, threads, log)

    sources = []
    for (j, i, ser) in deck.sources:
        if not (0 <= j < ny and 0 <= i < nx) or not grid.valid[j, i]:
            raise ValueError(f"point source at cell ({j}, {i}) is outside the grid or on no-data")
        sources.append((int(j), int(i), np.asarray(ser.times, float), np.asarray(ser.values, float)))
    hyd_times = np.unique(np.concatenate([src[2] for src in sources])) if sources else np.zeros(0)

    sim_time = float(deck.sim_time)
    dt_max = float(deck.initial_tstep)
    if dt_max <= 0:
        raise ValueError("initial_tstep must be > 0")
    alpha = min(float(deck.cfl), P.CFL_MAX)
    if alpha <= 0:
        raise ValueError("cfl must be > 0")
    saveint = float(deck.saveint or 0.0)
    do_save = on_save is not None and 0.0 < saveint <= sim_time
    k_save = 1

    track = Track.new((ny, nx), deck.arr_depth)
    wall0 = time.perf_counter()
    v_start = be.volume() * dx * dx
    vol_in = 0.0
    vol_out = 0.0
    steps = 0
    min_dt = float("inf")
    t = 0.0
    smax = be.observe(t, track)
    while t < sim_time:
        dt = dt_max if smax <= 0.0 else min(alpha * dx / smax, dt_max)
        nxt = sim_time
        if do_save:
            nxt = min(nxt, k_save * saveint)
        if hyd_times.size:
            k = int(np.searchsorted(hyd_times, t, side="right"))
            if k < hyd_times.size:
                nxt = min(nxt, float(hyd_times[k]))
        if dt >= nxt - t:
            dt = nxt - t
            t_new = nxt
        else:
            t_new = t + dt
        q_src = [float(np.interp(t, st, sv)) for (_, _, st, sv) in sources]

        edge_sum = be.step(dt)
        vol_out += edge_sum * (dt * dx)
        h = be.h
        for (j, i, _, _), q in zip(sources, q_src):
            hc = float(h[j, i])
            hn = hc + (q * dt) / dx
            hn = hn if hn > 0.0 else 0.0
            h[j, i] = hn
            vol_in += (hn - hc) * (dx * dx)

        t = t_new
        steps += 1
        min_dt = min(min_dt, dt)
        smax = be.observe(t, track)
        if do_save and t >= k_save * saveint:
            on_save(k_save, t, be.h)
            k_save += 1

    v_end = be.volume() * dx * dx
    wall = time.perf_counter() - wall0
    valid = grid.valid
    stats = {
        "steps": steps,
        "wall_s": wall,
        "t_end_s": t,
        "min_dt_s": (min_dt if steps else 0.0),
        "vol_in_m3": vol_in,
        "vol_out_m3": vol_out,
        "initial_volume_m3": v_start,
        "final_volume_m3": v_end,
        "mass_error_m3": v_end - v_start - vol_in + vol_out,
        "max_depth_m": float(track.hmax[valid].max()) if valid.any() else 0.0,
        "max_velocity_mps": float(track.vmax[valid].max()) if valid.any() else 0.0,
        "solver": s.name,
        "backend": be.name,
        "threads": be.threads,
    }
    stats["lia_check"] = lia_check(grid, track, h0, sources)
    return Result(stats, be.h, be.qx, be.qy, track, valid)


def _source_ref_depth(grid, j, i, qmax):
    """Reference depth of a point inflow: the larger of the Manning normal depth (steepest
    downhill bed slope next to the source, at least P.S_MIN) and the critical depth."""
    if qmax <= 0.0:
        return 0.0
    z, valid, dx = grid.z, grid.valid, grid.dx
    ny, nx = z.shape
    slope = 0.0
    for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        jj, ii = j + dj, i + di
        if 0 <= jj < ny and 0 <= ii < nx and valid[jj, ii]:
            slope = max(slope, (z[j, i] - z[jj, ii]) / dx)
    slope = max(slope, P.S_MIN)
    hn = (qmax * float(grid.n[j, i]) / np.sqrt(slope)) ** 0.6
    hc = (qmax * qmax / P.G) ** (1.0 / 3.0)
    return max(hn, hc)


def front_speed(inittm, valid, dx):
    """Fastest wetting-front speed from arrival times, over cells wetted after t = 0.

    Taken over a two-cell baseline (2 dx / |t(i+1) - t(i-1)|, along rows and columns, all
    three cells wetted after t = 0) so a front that steps one cell per time step does not
    read faster than it is.
    """
    ok = valid & (inittm > 0)
    best = 0.0
    for a, m in ((inittm, ok), (inittm.T, ok.T)):
        if a.shape[1] < 3:
            continue
        good = m[:, :-2] & m[:, 1:-1] & m[:, 2:]
        dt = np.abs(a[:, 2:] - a[:, :-2])
        good &= dt > 0
        if np.any(good):
            best = max(best, float((2.0 * dx / dt[good]).max()))
    return best


def lia_check(grid, track, h0, sources):
    """Section 9 applicability diagnostics. Read-only: they never feed back into the step."""
    valid, dx = grid.valid, grid.dx
    area = dx * dx
    wetted = float(np.count_nonzero(valid & (track.hmax > P.H_DRY))) * area
    fr_area = float(np.count_nonzero(valid & (track.frmax > P.FR_CHECK))) * area
    h_ref = float(h0[valid].max()) if valid.any() else 0.0
    for (j, i, st, sv) in sources:
        h_ref = max(h_ref, _source_ref_depth(grid, j, i, float(np.max(sv)) if sv.size else 0.0))
    v_front = front_speed(track.inittm, valid, dx)
    ref_speed = 2.0 * np.sqrt(P.G * h_ref)
    ratio = (v_front / ref_speed) if (ref_speed > 0 and v_front > 0) else None
    drops = int(np.count_nonzero(track.dropx)) + int(np.count_nonzero(track.dropy))
    head = float(track.head[0])
    reasons = []
    if wetted > 0 and fr_area > P.FR_AREA_FRAC * wetted:
        reasons.append(f"Fr > {P.FR_CHECK} on {100.0 * fr_area / wetted:.1f}% of the wetted area")
    if head > P.HEAD_RISE_MAX:
        reasons.append(f"total head rose {head:.3f} m along the flow")
    # drop_faces is reported but does not set the verdict: on a coarse grid every face of a
    # steep smooth slope steps more than a shallow flow depth, which is not the bed
    # discontinuity the drop limit is about.
    return {
        "max_face_froude": float(track.frmax[valid].max()) if valid.any() else 0.0,
        "wet_area_fr_gt_0_5_m2": fr_area,
        "wetted_area_m2": wetted,
        "front_speed_mps": v_front,
        "front_ref_depth_m": float(h_ref),
        "front_speed_ratio": None if ratio is None else float(ratio),
        "head_rise_m": head,
        "drop_faces": drops,
        "verdict": "use SWE (FV1) for this case" if reasons else "ok",
        "reasons": reasons,
    }


def write_asc(path, a, valid, deck, fmt="%.9g"):
    ny, nx = a.shape
    out = np.where(valid, a, P.NODATA)
    with open(path, "w") as f:
        f.write(f"ncols {nx}\nnrows {ny}\nxllcorner {deck.xll!r}\nyllcorner {deck.yll!r}\n"
                f"cellsize {float(deck.dx)!r}\nNODATA_value {int(P.NODATA)}\n")
        np.savetxt(f, out, fmt=fmt)


def run_deck(deck, solver, backend="auto", out_dir=None, theta=None, threads=None,
             log=None) -> dict:
    """Run `deck` with `solver` and write .max, .maxVc, .inittm, .maxtm and .stats.json.

    out_dir defaults to deck.dirroot. Depth snapshots `<resroot>-NNNN.wd` are written every
    deck.saveint seconds when 0 < saveint <= sim_time. Returns the stats dict.
    """
    out = Path(out_dir) if out_dir is not None else Path(deck.dirroot)
    out.mkdir(parents=True, exist_ok=True)
    root = deck.resroot
    valid = np.asarray(deck.valid, bool) & np.isfinite(deck.z)

    def on_save(k, t, h):
        write_asc(out / f"{root}-{k:04d}.wd", h, valid, deck)

    res = simulate(deck, solver, backend, theta=theta, threads=threads, log=log, on_save=on_save)
    tr = res.track
    never = tr.hmax <= 0.0
    write_asc(out / f"{root}.max", tr.hmax, res.valid, deck)
    write_asc(out / f"{root}.maxVc", tr.vmax, res.valid, deck)
    write_asc(out / f"{root}.inittm", tr.inittm, res.valid, deck)
    write_asc(out / f"{root}.maxtm", np.where(never, P.NODATA, tr.maxtm), res.valid, deck)
    with open(out / f"{root}.stats.json", "w") as f:
        json.dump(res.stats, f, indent=2)
    return res.stats
