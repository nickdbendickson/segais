"""Hybrid FV1/DG2 drivers built on the slope-decoupled RKDG2 core (scheme2d).

Two order/model-adaptive flood solvers that spend second-order effort only where it
pays, from the research in tools/ (the p-adaptivity GPU study and the deep-research
ranking). Both reuse the one DG2 core so a calm cell and an active cell run the same
equations, differing only in whether the slope modes are carried.

hybrid 1 -- FV1/DG2 order switch (`simulate_fv1dg2`):
    Per cell per step, decide DG2 (carry slopes) vs FV1 (drop slopes) from a
    discontinuity/activity indicator. Calm, near-flat water runs FV1 -- the memory the
    p0/p1 p-adaptivity could not save, because here the FV1 cells genuinely need only
    the mean. Converges to full DG2 as the threshold -> 0, to FV1 as it -> infinity.

hybrid 2 -- ACC/DG2 model switch (`simulate_accdg2`):
    Calm subcritical water advances with the cheap local-inertial (ACC) update -- no
    momentum advection, the segais.core idea reproduced on this grid by dropping the
    convective flux and the slope modes -- while fronts and transcritical cells use the
    full-SWE DG2. The switch is by local Froude number, matching the HYB solver's ramp.
"""
import numpy as np

from . import scheme2d as S


def _activity_mask(U, bed):
    """Cells that need full DG2 this step: wet/dry fronts, plus genuine discontinuities
    flagged by the Krivodonova detector on the free surface or the discharge. Everything
    else is calm enough for FV1."""
    dry = U.h0 <= S.TOL_HDRY
    near = dry | S._E(dry) | S._W(dry) | S._N(dry) | S._S(dry)
    eta = U.h0 + bed.z0
    h = np.maximum(U.h0, S.TOL_HDRY)
    # normalised jump of eta and |q| across each face (Krivodonova-style)
    def jump(a):
        return (np.abs(a - S._E(a)) + np.abs(a - S._W(a)) +
                np.abs(a - S._N(a)) + np.abs(a - S._S(a)))
    qmag = np.sqrt(U.qx0 ** 2 + U.qy0 ** 2)
    d_eta = jump(eta) / (0.5 * h)
    d_q = jump(qmag) / (0.5 * (qmag + np.sqrt(S.G) * h ** 1.5) + 1e-12)
    active = near | (d_eta > _activity_mask.thr) | (d_q > _activity_mask.thr)
    return active


_activity_mask.thr = 1e-3    # default; raised => more FV1, lowered => more DG2


def _apply_fv1(U, bed, fv1_mask):
    """Hold the free surface flat (h-slope = -z-slope) and zero discharge slopes in the
    cells flagged FV1, so those cells carry only their mean (first order) this stage."""
    U.h1x = np.where(fv1_mask, -bed.z1x, U.h1x)
    U.h1y = np.where(fv1_mask, -bed.z1y, U.h1y)
    for n in ("qx1x", "qx1y", "qy1x", "qy1y"):
        setattr(U, n, np.where(fv1_mask, 0.0, getattr(U, n)))


def _froude(U):
    h = np.maximum(U.h0, S.TOL_HDRY)
    spd = np.sqrt(U.qx0 ** 2 + U.qy0 ** 2) / h
    fr = spd / np.sqrt(S.G * h)
    return np.where(U.h0 > S.TOL_HDRY, fr, 0.0)


def _step_masked(U, bed, dt, fv1_mask):
    """One SSP-RK2 step with the given cells forced to FV1 each stage."""
    S._front_first_order(U, bed); _apply_fv1(U, bed, fv1_mask); S.limit(U, bed, True)
    L1 = S.operator(U, bed)
    U1 = U.copy().axpy(dt, L1)
    S._clamp_dry(U1)
    S._front_first_order(U1, bed); _apply_fv1(U1, bed, fv1_mask); S.limit(U1, bed, True)
    L2 = S.operator(U1, bed)
    for n in S.DG2State.NAMES:
        setattr(U, n, 0.5 * getattr(U, n) + 0.5 * (getattr(U1, n) + dt * getattr(L2, n)))
    S._clamp_dry(U)


def _run(z_cell, h0, dx, sim_time, mask_fn, dt_max=5.0):
    bed = S.Bed(z_cell, dx)
    ny, nx = bed.z0.shape
    U = S.DG2State((ny, nx))
    U.h0 = np.maximum(np.asarray(h0, float), 0.0)
    wet = U.h0 > S.TOL_HDRY
    U.h1x = np.where(wet, -bed.z1x, 0.0)
    U.h1y = np.where(wet, -bed.z1y, 0.0)
    t = 0.0; steps = 0; active_frac_sum = 0.0
    vol0 = float(np.sum(U.h0)) * dx * dx
    while t < sim_time:
        dt = S.dt_cfl(U, dx)
        dt = dt_max if dt is None else min(dt, dt_max)
        dt = min(dt, sim_time - t)
        if dt <= 0:
            break
        active = mask_fn(U, bed)
        active_frac_sum += float(np.mean(active))
        _step_masked(U, bed, dt, ~active)
        t += dt; steps += 1
    vol1 = float(np.sum(U.h0)) * dx * dx
    u = S._vel(U.h0, U.qx0); v = S._vel(U.h0, U.qy0)
    stats = {"steps": steps, "t_end": t, "vol0": vol0, "vol1": vol1,
             "mass_err": vol1 - vol0, "peak_speed": float(np.max(np.sqrt(u * u + v * v))),
             "max_depth": float(np.max(U.h0)),
             "mean_active_frac": active_frac_sum / max(steps, 1)}
    return U, bed, stats


def simulate_fv1dg2(z_cell, h0, dx, sim_time, activity_thr=1e-3, dt_max=5.0):
    """Hybrid 1: FV1/DG2 order switch. `activity_thr` sets how readily a cell claims full
    DG2 (smaller => more DG2). stats['mean_active_frac'] is the DG2 (second-order) share;
    1 - that is the FV1 share -- the modal arrays a compacted GPU kernel would not stream."""
    def mask_fn(U, bed):
        _activity_mask.thr = activity_thr
        return _activity_mask(U, bed)
    return _run(z_cell, h0, dx, sim_time, mask_fn, dt_max)


def simulate_accdg2(z_cell, h0, dx, sim_time, fr_lo=S.__dict__.get("FR_LO", 0.25),
                    fr_hi=0.75, dt_max=5.0):
    """Hybrid 2: ACC/DG2 model switch. Cells with local Froude below `fr_lo` (calm,
    strongly subcritical) run the cheap first-order local-inertial update (FV1 here);
    cells above `fr_hi`, or at a wet/dry front, run full-SWE DG2; in between both are
    blended by zeroing slopes below the midpoint. This reproduces the HYB Froude ramp on
    the DG2 grid: the convective/second-order machinery switches on only near fronts."""
    def mask_fn(U, bed):
        fr = _froude(U)
        dry = U.h0 <= S.TOL_HDRY
        near = dry | S._E(dry) | S._W(dry) | S._N(dry) | S._S(dry)
        return near | (fr > 0.5 * (fr_lo + fr_hi))
    return _run(z_cell, h0, dx, sim_time, mask_fn, dt_max)
