"""C++17/OpenMP build of the core (cpu.cpp), loaded with ctypes.

The library is compiled once and cached by `segais.kernel.cpu_backend.compile_cached`.
The thread count follows `segais.kernel.cpu_backend.threads_wanted(cells)` unless given
explicitly: SEGAIS_THREADS / DAMSAFETY_MF_THREADS / OMP_NUM_THREADS, else the allowed
cores capped at one thread per 16,384 cells.
"""
import ctypes
import os

import numpy as np

from . import params as P
from .._limits import check_grid_index_safe

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu.cpp")
_LIB = None

_d = ctypes.POINTER(ctypes.c_double)
_u8 = ctypes.POINTER(ctypes.c_uint8)


class Config(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in (
        "ny", "nx", "theta_mode", "ramp", "fric2d",
        "free_n", "free_s", "free_e", "free_w", "cbrt_iters")] + \
        [(k, ctypes.c_double) for k in (
            "dx", "theta", "g", "h_dry", "h_max", "h_vel", "h_ramp",
            "conv_cap", "h_check", "drop_ratio", "fr_low", "fr_high")]


def load_library(log=None):
    """Compile (cached) and load the core library. Raises if no compiler is available."""
    global _LIB
    if _LIB is not None:
        return _LIB
    from segais.kernel.cpu_backend import compile_cached, passive_openmp
    path = compile_cached("core", _SRC, [_SRC], log)
    passive_openmp()
    lib = ctypes.CDLL(path)
    lib.core_threads.argtypes = [ctypes.c_int]
    lib.core_threads.restype = ctypes.c_int
    lib.core_has_openmp.restype = ctypes.c_int
    lib.core_step.argtypes = [ctypes.POINTER(Config), ctypes.c_double,
                              _d, _d, _u8,
                              _d, _d, _d, _d, _d,
                              _d, _d, _u8, _d, _d, _u8, _d]
    lib.core_step.restype = ctypes.c_double
    lib.core_observe.argtypes = [ctypes.POINTER(Config), ctypes.c_double, ctypes.c_double,
                                 _d, _u8, _d, _d, _d, _d, _d, _d, _d, _d, _d, _d, _u8, _u8,
                                 _d, _u8, _u8, _d, _d, _d]
    lib.core_observe.restype = ctypes.c_double
    lib.core_seqsum.argtypes = [ctypes.c_int, ctypes.c_int, _d, _d]
    lib.core_seqsum.restype = ctypes.c_double
    _LIB = lib
    return lib


def _p(a):
    return a.ctypes.data_as(_d)


def _pu(a):
    return a.ctypes.data_as(_u8)


class CpuBackend:
    """Same interface as run.NumpyBackend: h, qx, qy, step(dt), observe(t, track), volume()."""

    name = "cpu"

    def __init__(self, grid, h0, threads=None, log=None):
        from segais.kernel.cpu_backend import threads_wanted
        self.lib = load_library(log)
        ny, nx = grid.z.shape
        check_grid_index_safe(ny, nx)
        self.threads = int(self.lib.core_threads(int(threads or threads_wanted(ny * nx))))
        self.grid = grid
        c = Config()
        c.ny, c.nx = ny, nx
        c.theta_mode, c.ramp, c.fric2d = grid.theta_mode, grid.ramp, int(grid.fric2d)
        c.free_n, c.free_s = int("N" in grid.free), int("S" in grid.free)
        c.free_e, c.free_w = int("E" in grid.free), int("W" in grid.free)
        c.cbrt_iters = P.CBRT_ITERS
        c.dx, c.theta, c.g = grid.dx, grid.theta, P.G
        c.h_dry, c.h_max, c.h_vel, c.h_ramp = P.H_DRY, P.H_MAX, P.H_VEL, P.H_RAMP
        c.conv_cap = P.CONV_CAP
        c.h_check, c.drop_ratio = P.H_CHECK, P.DROP_RATIO
        c.fr_low, c.fr_high = P.FR_LOW, P.FR_HIGH
        self.cfg = c
        self.z = np.ascontiguousarray(grid.z, dtype=np.float64)
        self.n = np.ascontiguousarray(grid.n, dtype=np.float64)
        self.valid = np.ascontiguousarray(grid.valid, dtype=np.uint8)
        self.h = np.ascontiguousarray(h0, dtype=np.float64).copy()
        self.qx = np.zeros((ny, nx + 1))
        self.qy = np.zeros((ny + 1, nx))
        self._nqx = np.zeros_like(self.qx)
        self._nqy = np.zeros_like(self.qy)
        self._hfx = np.zeros_like(self.qx)
        self._Fx = np.zeros_like(self.qx)
        self._wetx = np.zeros(self.qx.shape, np.uint8)
        self._hfy = np.zeros_like(self.qy)
        self._Fy = np.zeros_like(self.qy)
        self._wety = np.zeros(self.qy.shape, np.uint8)
        self._f = np.zeros((ny, nx))
        self._rows = np.zeros(ny)
        self._Ux = np.zeros((ny, nx))
        self._Uy = np.zeros((ny, nx))

    @property
    def label(self):
        return f"cpu ({self.threads} threads)"

    def step(self, dt):
        s = self.lib.core_step(
            ctypes.byref(self.cfg), float(dt), _p(self.z), _p(self.n), _pu(self.valid),
            _p(self.h), _p(self.qx), _p(self.qy), _p(self._nqx), _p(self._nqy),
            _p(self._hfx), _p(self._Fx), _pu(self._wetx),
            _p(self._hfy), _p(self._Fy), _pu(self._wety), _p(self._f))
        self.qx, self._nqx = self._nqx, self.qx
        self.qy, self._nqy = self._nqy, self.qy
        return float(s)

    def observe(self, t, track):
        return float(self.lib.core_observe(
            ctypes.byref(self.cfg), float(t), float(track.arr_depth),
            _p(self.z), _pu(self.valid), _p(self.h), _p(self.qx), _p(self.qy),
            _p(track.hmax), _p(track.vmax), _p(track.inittm), _p(track.maxtm),
            _p(track.frmax), _p(track.relx), _p(track.rely), _pu(track.dropx), _pu(track.dropy),
            _p(track.tfront), _pu(track.deep), _pu(track.recede),
            _p(self._Ux), _p(self._Uy), _p(self._rows)))

    def volume(self):
        ny, nx = self.h.shape
        return float(self.lib.core_seqsum(ny, nx, _p(self.h), _p(self._rows)))
