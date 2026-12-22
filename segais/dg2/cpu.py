"""C++17/OpenMP build of the DG2 core (cpu.cpp), loaded with ctypes.

One call does one SSP-RK2 step, bit-identical to scheme2d.step_dg2 (same operations in
the same order, compiled with -ffp-contract=off). dt is computed by the identical NumPy
dt_cfl in the driver and passed in, so no floating reduction happens in C++.
"""
import ctypes
import os

import numpy as np

from . import scheme2d as S

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu.cpp")
_LIB = None
_d = ctypes.POINTER(ctypes.c_double)
_u8 = ctypes.POINTER(ctypes.c_uint8)


class Config(ctypes.Structure):
    _fields_ = [("ny", ctypes.c_int32), ("nx", ctypes.c_int32), ("limiter", ctypes.c_int32)] + \
        [(k, ctypes.c_double) for k in
         ("dx", "g", "tol_hdry", "tol_face", "inv_sqrt3", "m_thr")]


def load_library(log=None):
    """Compile (cached) and load the DG2 library. Raises if no compiler is available."""
    global _LIB
    if _LIB is not None:
        return _LIB
    from segais.kernel.cpu_backend import compile_cached, passive_openmp
    path = compile_cached("dg2", _SRC, [_SRC], log)
    passive_openmp()
    lib = ctypes.CDLL(path)
    lib.dg2_has_openmp.restype = ctypes.c_int
    lib.dg2_threads.argtypes = [ctypes.c_int]
    lib.dg2_threads.restype = ctypes.c_int
    lib.dg2_step.argtypes = [ctypes.POINTER(Config), ctypes.c_double] + [_d] * 12
    lib.dg2_step.restype = None
    lib.dg2_step_masked.argtypes = [ctypes.POINTER(Config), ctypes.c_double] + [_d] * 12 + [_u8]
    lib.dg2_step_masked.restype = None
    _LIB = lib
    return lib


def _cfg(bed, limiter):
    ny, nx = bed.z0.shape
    return Config(int(ny), int(nx), int(bool(limiter)),
                  float(bed.dx), float(S.G), float(S.TOL_HDRY), float(S.TOL_FACE),
                  float(S.INV_SQRT3), float(S.M_THR))


def _pp(a):
    return a.ctypes.data_as(_d)


def step_dg2_cpu(U, bed, dt, limiter=True, lib=None):
    """One SSP-RK2 step on the compiled kernel, modifying U in place. The nine mode
    arrays and the three bed arrays must be C-contiguous float64 (they are, as built by
    DG2State / Bed)."""
    lib = lib or load_library()
    cfg = _cfg(bed, limiter)
    args = [U.h0, U.h1x, U.h1y, U.qx0, U.qx1x, U.qx1y, U.qy0, U.qy1x, U.qy1y,
            bed.z0, bed.z1x, bed.z1y]
    for a in args:
        assert a.flags["C_CONTIGUOUS"] and a.dtype == np.float64
    lib.dg2_step(ctypes.byref(cfg), ctypes.c_double(float(dt)), *[_pp(a) for a in args])
    return U


def step_masked_cpu(U, bed, dt, fv1_mask, lib=None):
    """One SSP-RK2 step on the compiled kernel with the fv1_mask cells forced to FV1 each
    stage (hybrid._step_masked), modifying U in place. fv1_mask is a (ny, nx) bool/uint8
    array of the cells to hold first-order (the complement of the DG2-active cells)."""
    lib = lib or load_library()
    cfg = _cfg(bed, True)
    mask = np.ascontiguousarray(fv1_mask, dtype=np.uint8)
    args = [U.h0, U.h1x, U.h1y, U.qx0, U.qx1x, U.qx1y, U.qy0, U.qy1x, U.qy1y,
            bed.z0, bed.z1x, bed.z1y]
    for a in args:
        assert a.flags["C_CONTIGUOUS"] and a.dtype == np.float64
    lib.dg2_step_masked(ctypes.byref(cfg), ctypes.c_double(float(dt)),
                        *[_pp(a) for a in args], mask.ctypes.data_as(_u8))
    return U


def _run_hybrid_cpu(z_cell, h0, dx, sim_time, mask_fn, dt_max=5.0):
    """hybrid._run but each step on the compiled masked kernel. Bit-identical: the mask
    and dt are the same NumPy expressions as the reference, only the heavy step is in C++."""
    lib = load_library()
    bed = S.Bed(z_cell, dx)
    ny, nx = bed.z0.shape
    U = S.DG2State((ny, nx))
    U.h0 = np.ascontiguousarray(np.maximum(np.asarray(h0, float), 0.0))
    wet = U.h0 > S.TOL_HDRY
    U.h1x = np.ascontiguousarray(np.where(wet, -bed.z1x, 0.0))
    U.h1y = np.ascontiguousarray(np.where(wet, -bed.z1y, 0.0))
    t = 0.0
    steps = 0
    active_frac_sum = 0.0
    vol0 = float(np.sum(U.h0)) * dx * dx
    while t < sim_time:
        dt = S.dt_cfl(U, dx)
        dt = dt_max if dt is None else min(dt, dt_max)
        dt = min(dt, sim_time - t)
        if dt <= 0:
            break
        active = mask_fn(U, bed)
        active_frac_sum += float(np.mean(active))
        step_masked_cpu(U, bed, dt, ~active, lib=lib)
        t += dt
        steps += 1
    vol1 = float(np.sum(U.h0)) * dx * dx
    u = S._vel(U.h0, U.qx0)
    v = S._vel(U.h0, U.qy0)
    stats = {"steps": steps, "t_end": t, "vol0": vol0, "vol1": vol1,
             "mass_err": vol1 - vol0, "peak_speed": float(np.max(np.sqrt(u * u + v * v))),
             "max_depth": float(np.max(U.h0)),
             "mean_active_frac": active_frac_sum / max(steps, 1)}
    return U, bed, stats


def simulate_fv1dg2_cpu(z_cell, h0, dx, sim_time, activity_thr=1e-3, dt_max=5.0):
    """Hybrid 1 (FV1/DG2 order switch) on the compiled kernel. Reuses the NumPy activity
    mask, so bit-identical to hybrid.simulate_fv1dg2."""
    from .hybrid import _activity_mask

    def mask_fn(U, bed):
        _activity_mask.thr = activity_thr
        return _activity_mask(U, bed)
    return _run_hybrid_cpu(z_cell, h0, dx, sim_time, mask_fn, dt_max)


def simulate_accdg2_cpu(z_cell, h0, dx, sim_time, fr_lo=S.__dict__.get("FR_LO", 0.25),
                        fr_hi=0.75, dt_max=5.0):
    """Hybrid 2 (ACC/DG2 Froude switch) on the compiled kernel. Reuses the NumPy Froude
    mask, so bit-identical to hybrid.simulate_accdg2. The fr_lo default mirrors that
    function's binding exactly (not a bare 0.25) so the two can never drift."""
    from .hybrid import _froude

    def mask_fn(U, bed):
        fr = _froude(U)
        dry = U.h0 <= S.TOL_HDRY
        near = dry | S._E(dry) | S._W(dry) | S._N(dry) | S._S(dry)
        return near | (fr > 0.5 * (fr_lo + fr_hi))
    return _run_hybrid_cpu(z_cell, h0, dx, sim_time, mask_fn, dt_max)


def simulate_dg2_cpu(z_cell, h0, dx, sim_time, dt_max=5.0, limiter=True):
    """CLI/driver entry: same as scheme2d.simulate_dg2 but each step runs on the compiled
    kernel. dt per step is the NumPy dt_cfl (bit-identical reduction), so the whole run is
    bit-identical to the NumPy build."""
    lib = load_library()
    bed = S.Bed(z_cell, dx)
    ny, nx = bed.z0.shape
    U = S.DG2State((ny, nx))
    U.h0 = np.ascontiguousarray(np.maximum(np.asarray(h0, float), 0.0))
    wet = U.h0 > S.TOL_HDRY
    U.h1x = np.ascontiguousarray(np.where(wet, -bed.z1x, 0.0))
    U.h1y = np.ascontiguousarray(np.where(wet, -bed.z1y, 0.0))
    t = 0.0
    steps = 0
    vol0 = float(np.sum(U.h0)) * dx * dx
    while t < sim_time:
        dt = S.dt_cfl(U, dx)
        dt = dt_max if dt is None else min(dt, dt_max)
        dt = min(dt, sim_time - t)
        if dt <= 0:
            break
        step_dg2_cpu(U, bed, dt, limiter=limiter, lib=lib)
        t += dt
        steps += 1
    vol1 = float(np.sum(U.h0)) * dx * dx
    u = S._vel(U.h0, U.qx0)
    v = S._vel(U.h0, U.qy0)
    stats = {"steps": steps, "t_end": t, "vol0": vol0, "vol1": vol1,
             "mass_err": vol1 - vol0, "peak_speed": float(np.max(np.sqrt(u * u + v * v))),
             "max_depth": float(np.max(U.h0))}
    return U, bed, stats
