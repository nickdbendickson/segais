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
    frmax: np.ndarray        # section 9: per cell, max face Froude number where h > H_CHECK
    relx: np.ndarray         # section 9b: per x face, max |dH/h1| over time ([C19] Eq. 60); -1 never checked
    rely: np.ndarray
    dropx: np.ndarray        # section 9b: x faces where z1 - z2 > DROP_RATIO * h1 at some time
    dropy: np.ndarray
    tfront: np.ndarray       # section 9b: first time h > H_DRY (-9999 never)
    deep: np.ndarray         # section 9b: cell has held h > H_CHECK
    recede: np.ndarray       # section 9b: cell went from h > H_CHECK to h < H_DRY

    @classmethod
    def new(cls, shape, arr_depth):
        ny, nx = shape
        return cls(np.zeros(shape), np.zeros(shape), np.full(shape, P.NODATA),
                   np.full(shape, P.NODATA), float(arr_depth), np.zeros(shape),
                   np.full((ny, nx + 1), -1.0), np.full((ny + 1, nx), -1.0),
                   np.zeros((ny, nx + 1), np.uint8), np.zeros((ny + 1, nx), np.uint8),
                   np.full(shape, P.NODATA), np.zeros(shape, np.uint8),
                   np.zeros(shape, np.uint8))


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
    if s.experimental and log:
        log(f"{s.name} is experimental: on the Absaraka and Soukup tests it scored no better "
            "than acc and spread more (see segais/core/README.md)")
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
        "experimental": s.experimental,
        "backend": be.name,
        "threads": be.threads,
    }
    stats["lia_check"] = lia_check(grid, track)
    return Result(stats, be.h, be.qx, be.qy, track, valid)


def front_speeds(tfront, valid, dx):
    """Local wetting-front speed of every cell wetted after t = 0 (arrival-time gradient).

    tfront is the first time each cell held more than H_DRY. A cell's speed is
    dx / (t_cell - t_earliest), with t_earliest the earliest arrival among its four
    neighbours that were wet before it (t = 0 counts). Cells with no such neighbour
    are left out.
    """
    ny, nx = tfront.shape
    big = np.inf
    t = np.where(valid & (tfront >= 0), tfront, big)
    pad = np.full((ny + 2, nx + 2), big)
    pad[1:-1, 1:-1] = t
    nb = np.minimum(np.minimum(pad[:-2, 1:-1], pad[2:, 1:-1]),
                    np.minimum(pad[1:-1, :-2], pad[1:-1, 2:]))
    sel = valid & (tfront > 0) & (nb < t)
    return dx / (t[sel] - nb[sel])


def lia_check(grid, track):
    """Section 9b: [C19]'s applicability criteria. Read-only, never fed back into the step."""
    valid, dx = grid.valid, grid.dx
    v = front_speeds(track.tfront, valid, dx)
    u_f = float(np.median(v)) if v.size else None
    u_lim = float(np.sqrt(P.G * P.H_LIM / 2.0))
    front_ok = True if u_f is None else bool(u_f <= u_lim)
    r = np.concatenate([track.relx.ravel(), track.rely.ravel()])
    r = r[r >= 0.0]
    fin = r[np.isfinite(r)]
    rel = float(np.percentile(fin, P.REL_HEAD_PCT)) if fin.size else 0.0
    rel_max = float(fin.max()) if fin.size else 0.0
    sup_pct = 100.0 * (r.size - fin.size) / r.size if r.size else 0.0
    drops = int(np.count_nonzero(track.dropx)) + int(np.count_nonzero(track.dropy))
    receding = int(np.count_nonzero(track.recede & valid))
    reasons = []
    if not front_ok:
        reasons.append(f"median wetting-front speed {u_f:.3f} m/s > {u_lim:.3f} m/s "
                       f"(front shock {2.0 * u_f * u_f / P.G:.3f} m > {P.H_LIM} m) [C19 Sec. 7.1]")
    if rel > P.REL_HEAD_MAX:
        reasons.append(f"spurious relative head change {rel:.3f} > {P.REL_HEAD_MAX} on "
                       f"{100 - P.REL_HEAD_PCT:g} % of checked faces [C19 Sec. 7.2, Eq. 60]")
    if sup_pct > P.SUPERCRITICAL_PCT_MAX:
        reasons.append(f"flow went supercritical on {sup_pct:.1f} % of checked faces "
                       f"(limit {P.SUPERCRITICAL_PCT_MAX:g} %); the model has no "
                       f"supercritical regime [C19 Sec. 7.2]")
    return {
        "front_speed_mps": u_f,
        "front_shock_height_m": None if u_f is None else 2.0 * u_f * u_f / P.G,
        "front_speed_limit_mps": u_lim,
        "front_cells": int(v.size),
        "front_ok": front_ok,
        "rel_head_change": rel,
        "rel_head_change_max": rel_max,
        "head_faces": int(r.size),
        "supercritical_faces_pct": sup_pct,
        "drop_faces": drops,
        "receding_cells": receding,
        "max_face_froude": float(track.frmax[valid].max()) if valid.any() else 0.0,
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
    # arrival and time of maximum in hours, the convention of .inittm / .maxtm (they were
    # written in seconds before 2026-12-04)
    write_asc(out / f"{root}.inittm", np.where(tr.inittm >= 0.0, tr.inittm / 3600.0, P.NODATA),
              res.valid, deck)
    write_asc(out / f"{root}.maxtm", np.where(never, P.NODATA, tr.maxtm / 3600.0), res.valid, deck)
    res.stats.setdefault("z_units", deck.z_units)
    res.stats.setdefault("xy_units", deck.xy_units)
    with open(out / f"{root}.stats.json", "w") as f:
        json.dump(res.stats, f, indent=2)
    return res.stats
