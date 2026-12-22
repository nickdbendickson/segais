"""Two-level local (multirate) time stepping for the slope-decoupled RKDG2 core.

On a large calm domain carrying a thin advancing front, the global CFL step is throttled
by the few fast front cells, so the calm majority take needlessly many tiny steps. Here
the active cells (the front, from the same activity mask the FV1/DG2 hybrid uses, dilated
by a buffer) sub-cycle M small steps dt_c/M while the calm cells take one big step dt_c.

Scope: FULLY WET domains with internal (wet-bore) fronts. The conservative coupling below is
a flux identity; the positivity clamp (_clamp_dry) is a per-cell NON-flux term that sub-
cycling a wet/dry front would fire differently from the global scheme (breaking mass
conservation, and the full-array front can go unstable). So the driver DEFERS to the global
scheme whenever any cell is dry -- wetting/drying + LTS needs the special front treatment of
Trahan & Dawson (2012) and is left as future work.

Conservative coupling (Osher-Sanders / Krivodonova frozen shared-face flux). Each coarse
step the interface flux PHI is frozen once from U^n via the same reconstruction/Riemann
path operator() uses, then injected into BOTH levels at every coarse/fine face: the base
scheme already stores exactly one flux per face (shared by its two neighbours), so a coarse
cell and its sub-cycling fine neighbour exchange the identical float with opposite sign ->
mass telescopes to the walls exactly as in the global scheme (machine precision). All
updates go through operator_inject() + the SSP-RK2 combine -- no flux is applied outside
the operator -- so the per-cell K18 C-property transfers unchanged and lake-at-rest stays
machine-exact (at rest PHI's mass flux is 0, so nothing moves). Because the two levels are
coupled only through the frozen PHI, neither reads the other's live interface state, so the
fine sub-cycle and the coarse step are order-independent. See tools/dg2_lts_notes.md.

NumPy reference. `step_dg2_lts` advances the whole array each sub-step and commits only the
level being advanced; `crop=True` (the driver default) instead runs the fine sub-cycle on
the active region's bounding box, agreeing with the full-array path to machine precision
(<=1e-8; not bit-exact, as the two take different-shaped array ops). In this NumPy build the
wall-clock is ~break-even: the win is the reduced coarse/sync-step count (calm cells advance
once per big step, not every small one), which NumPy's whole-array ops cannot cash in -- it
materialises only in a kernel that streams/updates just the active cells (active-cell
compaction, the GPU memory-traffic reduction). Conservation and well-balancing hold either
way. See tools/dg2_lts_notes.md.
"""
import numpy as np

from . import scheme2d as S
from .hybrid import _activity_mask


def _active(U, bed, thr):
    """Active-cell mask (fronts + Krivodonova jumps) at threshold `thr`, via the hybrid."""
    _activity_mask.thr = thr
    return _activity_mask(U, bed)


def _dilate(mask, k):
    """Grow a boolean cell mask by k cells (4-neighbour, reflective replicate at walls)."""
    m = mask
    for _ in range(k):
        m = m | S._E(m) | S._W(m) | S._N(m) | S._S(m)
    return m


def _interface_masks(fine):
    """Boolean face masks: a face is an interface face iff exactly one side is fine.
    x-faces (ny,nx+1) in ifx, y-faces (ny+1,nx) in ify. Domain-wall faces are never
    interface (the buffer keeps fronts away from them)."""
    ny, nx = fine.shape
    ifx = np.zeros((ny, nx + 1), bool)
    ify = np.zeros((ny + 1, nx), bool)
    ifx[:, 1:nx] = fine[:, :-1] ^ fine[:, 1:]
    ify[1:ny, :] = fine[:-1, :] ^ fine[1:, :]
    return ifx, ify


def _frozen_interface_flux(U, bed, limiter=True):
    """Freeze the six Riemann face-flux arrays at t^n, via exactly the path operator()
    takes in stage 1 of step_dg2 (front_first_order -> limit -> wet/dry redefine ->
    face assembly). Used only at the interface faces, where it bit-matches what operator()
    would compute there -- so injecting it is identity at rest (well-balancing preserved)."""
    Up = U.copy()
    S._front_first_order(Up, bed)
    S.limit(Up, bed, limiter)
    Uw = S._wellbalanced_slopes(Up)
    Fx_h, Fx_qx, Fx_qy, Fy_h, Fy_qy, Fy_qx = S._assemble_faces(Uw, bed)
    return {"Fx_h": Fx_h, "Fx_qx": Fx_qx, "Fx_qy": Fx_qy,
            "Fy_h": Fy_h, "Fy_qy": Fy_qy, "Fy_qx": Fy_qx}


def _dt_cfl_mask(U, dx, mask):
    """Global-form CFL step restricted to the wet cells within `mask` (None if none)."""
    wet = (U.h0 > S.TOL_HDRY) & mask
    if not np.any(wet):
        return None
    h = U.h0[wet]
    u = np.abs(U.qx0[wet] / h)
    v = np.abs(U.qy0[wet] / h)
    c = np.sqrt(S.G * h)
    smax = max(float(np.max(u + c)), float(np.max(v + c)))
    return S.CFL * dx / smax if smax > 0 else None


def _heun_masked(U, bed, dt, cells, Phi, ifx, ify, limiter):
    """One SSP-RK2 (Heun) step of size dt that advances only `cells`, with the interface
    face fluxes frozen to Phi. Cells outside `cells` are restored to their entry value, so
    they act as frozen ghosts for the advancing level. Mirrors step_dg2 operation-for-
    operation (so an all-True `cells` with Phi=None reproduces step_dg2) then masks."""
    keep = {n: getattr(U, n).copy() for n in S.DG2State.NAMES}
    S._front_first_order(U, bed)
    S.limit(U, bed, limiter)
    L1 = S.operator_inject(U, bed, Phi, ifx, ify)
    U1 = U.copy().axpy(dt, L1)
    S._clamp_dry(U1)
    S._front_first_order(U1, bed)
    S.limit(U1, bed, limiter)
    L2 = S.operator_inject(U1, bed, Phi, ifx, ify)
    for n in S.DG2State.NAMES:
        setattr(U, n, 0.5 * getattr(U, n) + 0.5 * (getattr(U1, n) + dt * getattr(L2, n)))
    S._clamp_dry(U)
    for n in S.DG2State.NAMES:
        setattr(U, n, np.where(cells, getattr(U, n), keep[n]))


def _bbox(mask, halo, ny, nx):
    """Bounding box (i0,i1,j0,j1) of True cells in `mask`, grown by `halo` and clamped to
    the grid. The grown ring is coarse (or a true wall), so cropping the fine sub-cycle to
    this box leaves every fine cell at least `halo` cells from a (spurious) box-edge wall."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    i0 = max(int(rows[0]) - halo, 0); i1 = min(int(rows[-1]) + 1 + halo, ny)
    j0 = max(int(cols[0]) - halo, 0); j1 = min(int(cols[-1]) + 1 + halo, nx)
    return i0, i1, j0, j1


def _sub_bed(bed, i0, i1, j0, j1):
    b = S.Bed.__new__(S.Bed)
    b.dx = bed.dx
    b.z0 = bed.z0[i0:i1, j0:j1]
    b.z1x = bed.z1x[i0:i1, j0:j1]
    b.z1y = bed.z1y[i0:i1, j0:j1]
    b.z = bed.z[i0:i1, j0:j1]
    return b


def _fine_subcycle_cropped(U, bed, dt_f, M, fine, Phi, ifx, ify, limiter):
    """Advance the fine cells M sub-steps of dt_f, operating only on the active region's
    bounding box (+1 halo). Bit-identical to the full-array sub-cycle for the fine cells,
    because a fine cell is >=1 cell from any box edge, so its stencil and faces never touch
    the box-edge wall treatment; the halo ring is coarse (frozen) and discarded."""
    ny, nx = U.h0.shape
    i0, i1, j0, j1 = _bbox(fine, 1, ny, nx)
    bedb = _sub_bed(bed, i0, i1, j0, j1)
    Ub = S.DG2State((i1 - i0, j1 - j0))
    for n in S.DG2State.NAMES:
        setattr(Ub, n, getattr(U, n)[i0:i1, j0:j1].copy())
    fineb = fine[i0:i1, j0:j1]
    ifxb = ifx[i0:i1, j0:j1 + 1]
    ifyb = ify[i0:i1 + 1, j0:j1]
    Phib = {"Fx_h": Phi["Fx_h"][i0:i1, j0:j1 + 1], "Fx_qx": Phi["Fx_qx"][i0:i1, j0:j1 + 1],
            "Fx_qy": Phi["Fx_qy"][i0:i1, j0:j1 + 1], "Fy_h": Phi["Fy_h"][i0:i1 + 1, j0:j1],
            "Fy_qy": Phi["Fy_qy"][i0:i1 + 1, j0:j1], "Fy_qx": Phi["Fy_qx"][i0:i1 + 1, j0:j1]}
    for _ in range(M):
        _heun_masked(Ub, bedb, dt_f, fineb, Phib, ifxb, ifyb, limiter)
    for n in S.DG2State.NAMES:
        block = getattr(U, n)[i0:i1, j0:j1]
        getattr(U, n)[i0:i1, j0:j1] = np.where(fineb, getattr(Ub, n), block)


def step_dg2_lts(U, bed, dt_c, fine, M, limiter=True, crop=True):
    """One 2-level LTS step: the fine cells sub-cycle M steps of dt_c/M, then the coarse
    cells (~fine) take one step dt_c, coupled by the frozen interface flux. `crop` runs the
    fine sub-cycle on the active bounding box only (the speed win); crop=False uses the full
    array (the correctness reference). In place; returns U."""
    ifx, ify = _interface_masks(fine)
    Phi = _frozen_interface_flux(U, bed, limiter)
    dt_f = dt_c / M
    if crop:
        _fine_subcycle_cropped(U, bed, dt_f, M, fine, Phi, ifx, ify, limiter)
    else:
        for _ in range(M):
            _heun_masked(U, bed, dt_f, fine, Phi, ifx, ify, limiter)
    _heun_masked(U, bed, dt_c, ~fine, Phi, ifx, ify, limiter)
    return U


def simulate_dg2_lts(z_cell, h0, dx, sim_time, activity_thr=1e-3, Mmax=8, dt_max=5.0,
                     limiter=True, crop=True):
    """Closed-wall DG2 run with 2-level local timestepping. Calm cells advance at the calm
    CFL; active cells (and a buffer) sub-cycle at the front CFL. Falls back to a plain global
    step_dg2 when the domain is all-calm (lake-at-rest -> byte-identical to simulate_dg2),
    all-active, or the rate ratio M collapses to 1. Returns (U, bed, stats)."""
    bed = S.Bed(z_cell, dx)
    ny, nx = bed.z0.shape
    U = S.DG2State((ny, nx))
    U.h0 = np.maximum(np.asarray(h0, float), 0.0)
    wet = U.h0 > S.TOL_HDRY
    U.h1x = np.where(wet, -bed.z1x, 0.0)
    U.h1y = np.where(wet, -bed.z1y, 0.0)
    t = 0.0
    steps = 0            # LTS outer (coarse) steps
    global_steps = 0     # plain-step_dg2 fallbacks
    m_sum = 0.0
    finefrac_sum = 0.0
    global_equiv = 0.0   # fine dt's a global solver would have needed (~ sync-step count)
    vol0 = float(np.sum(U.h0)) * dx * dx

    def _global(dt):
        nonlocal t, global_steps, global_equiv
        dt = min(dt, sim_time - t)
        if dt <= 0:
            return False
        S.step_dg2(U, bed, dt, limiter)
        t += dt
        global_steps += 1
        global_equiv += 1.0
        return True

    while t < sim_time:
        if np.any(U.h0 <= S.TOL_HDRY):
            # Wetting/drying is out of scope for this LTS. The conservative coupling is a
            # FLUX identity (telescoping shared face fluxes); the positivity clamp
            # (_clamp_dry) is a per-cell NON-flux term, and sub-cycling the front fires it
            # differently than the global scheme (the global clamp may be exactly zero on a
            # well-resolved front while the sub-cycled front clamps a small but non-zero
            # mass), so mass is no longer machine-exact -- and the full-array front can go
            # unstable. Defer to the global scheme, which handles wet/dry exactly. The LTS
            # therefore accelerates fully-wet calm domains with internal (wet-bore) fronts;
            # wetting/drying + LTS needs the special front treatment of Trahan & Dawson
            # (2012) and is left as future work (see tools/dg2_lts_notes.md).
            dtg = S.dt_cfl(U, dx)
            dtg = dt_max if dtg is None else min(dtg, dt_max)
            if not _global(dtg):
                break
            finefrac_sum += 0.0
            continue
        active = _active(U, bed, activity_thr)
        dt_fine = _dt_cfl_mask(U, dx, active)
        dt_coarse = _dt_cfl_mask(U, dx, ~active)
        if dt_fine is None or dt_coarse is None:
            # all-calm or all-active: one global step at the global CFL
            dtg = S.dt_cfl(U, dx)
            dtg = dt_max if dtg is None else min(dtg, dt_max)
            if not _global(dtg):
                break
            finefrac_sum += float(np.mean(active))
            continue
        M = min(Mmax, max(1, int(np.ceil(dt_coarse / dt_fine))))
        if M == 1:
            if not _global(min(dt_coarse, dt_max)):
                break
            finefrac_sum += float(np.mean(active))
            continue
        buffer = int(np.ceil(S.CFL * M)) + 1
        fine = _dilate(active, buffer)
        if fine.all():
            if not _global(min(dt_fine, dt_max)):
                break
            finefrac_sum += 1.0
            continue
        dt_c = min(dt_coarse, M * dt_fine, dt_max, sim_time - t)
        if dt_c <= 0:
            break
        step_dg2_lts(U, bed, dt_c, fine, M, limiter, crop=crop)
        t += dt_c
        steps += 1
        m_sum += M
        finefrac_sum += float(np.mean(fine))
        global_equiv += dt_c / dt_fine

    vol1 = float(np.sum(U.h0)) * dx * dx
    u = S._vel(U.h0, U.qx0)
    v = S._vel(U.h0, U.qy0)
    total_steps = steps + global_steps
    stats = {"steps": steps, "global_steps": global_steps, "total_steps": total_steps,
             "t_end": t, "vol0": vol0, "vol1": vol1, "mass_err": vol1 - vol0,
             "peak_speed": float(np.max(np.sqrt(u * u + v * v))),
             "max_depth": float(np.max(U.h0)),
             "mean_M": m_sum / max(steps, 1),
             "mean_fine_frac": finefrac_sum / max(total_steps, 1),
             "global_steps_equiv": global_equiv}
    return U, bed, stats
