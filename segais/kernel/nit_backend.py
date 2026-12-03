"""NIT CPU backend.

Compiles cpu_kernels_nit.cpp (OpenMP) on first use and exposes nit_step_cpu
via ctypes. Used by the CLI when --solver nit --backend cpu.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "cpu_kernels_nit.cpp"
_LIB = None


def _build():
    global _LIB
    if _LIB is not None:
        return _LIB
    out = Path(tempfile.gettempdir()) / "libnit_cpu.so"
    cmd = ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", "-o", str(out), str(SRC)]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lib = ctypes.CDLL(str(out))
    lib.nit_step_cpu.argtypes = (
        [ctypes.POINTER(ctypes.c_double)] * 6
        + [ctypes.c_int] * 4
        + [ctypes.c_double] * 5
    )
    lib.nit_step_cpu.restype = ctypes.c_int
    _LIB = lib
    return lib


def nit_step_cpu(eta, qx, qy, tables, dt, n=0.05):
    """One higher-sill NIT step on the CPU kernel. Updates eta, qx, qy in place."""
    lib = _build()
    ny, nx = eta.shape
    s = np.ascontiguousarray(tables["s"].reshape(ny * nx, -1))
    fx = np.ascontiguousarray(tables["faces_x"])
    fy = np.ascontiguousarray(tables["faces_y"])
    lib.nit_step_cpu(
        eta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ny, nx, s.shape[1], fx.shape[-1],
        float(tables["dx"]), float(tables["dx_fine"]), float(tables["asub"]),
        float(dt), float(n),
    )
    return eta, qx, qy
