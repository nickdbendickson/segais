"""NIT CPU backend.

Compiles cpu_kernels_nit.cpp (OpenMP) on first use and exposes nit_step_cpu
via ctypes. Used by the CLI when --solver nit --backend cpu.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "cpu_kernels_nit.cpp"
_LIB = None


def _build():
    """Compile cpu_kernels_nit.cpp once per source/compiler (cached in ~/.cache/segais).

    Uses the same compiler and OpenMP detection as the HYB build, so Apple clang with
    Homebrew libomp works, and a missing OpenMP builds a one-core library instead of
    failing. The library is renamed into place, so parallel runs never share a
    half-written file.
    """
    global _LIB
    if _LIB is not None:
        return _LIB
    from .cpu_backend import compile_cached, passive_openmp
    out = compile_cached("nit", str(SRC), [str(SRC)])
    passive_openmp()
    lib = ctypes.CDLL(out)
    lib.nit_step_cpu.argtypes = (
        [ctypes.POINTER(ctypes.c_double)] * 7
        + [ctypes.c_int] * 4
        + [ctypes.c_double] * 4
    )
    lib.nit_step_cpu.restype = ctypes.c_int
    _LIB = lib
    return lib


def nit_step_cpu(eta, qx, qy, tables, dt, n=0.05):
    """One higher-sill NIT step on the CPU kernel. Updates eta, qx, qy in place.

    n is a scalar or a coarse-grid Manning field.
    """
    lib = _build()
    ny, nx = eta.shape
    s = np.ascontiguousarray(tables["s"].reshape(ny * nx, -1))
    fx = np.ascontiguousarray(tables["faces_x"])
    fy = np.ascontiguousarray(tables["faces_y"])
    n_cell = np.ascontiguousarray(np.broadcast_to(np.asarray(n, float), (ny, nx)), dtype=np.float64)
    eta_c = np.ascontiguousarray(eta, dtype=np.float64)
    qx_c = np.ascontiguousarray(qx, dtype=np.float64)
    qy_c = np.ascontiguousarray(qy, dtype=np.float64)
    lib.nit_step_cpu(
        eta_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qy_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ny, nx, s.shape[1], fx.shape[-1],
        float(tables["dx"]), float(tables["dx_fine"]), float(tables["asub"]),
        float(dt),
    )
    if eta_c is not eta:
        eta[...] = eta_c
    if qx_c is not qx:
        qx[...] = qx_c
    if qy_c is not qy:
        qy[...] = qy_c
    return eta, qx, qy
