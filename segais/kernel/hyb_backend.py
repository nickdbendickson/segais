"""Boann HYB backend definitions (Boann 8.4.0): the Froude-switched solver's compiled kernels.

kernels_hyb.metal holds the scheme of engine_hyb._step once, for the Mac's GPU (Metal, float) and
for the CPU build (cpu_kernels_hyb.cpp, double: the same arithmetic as the NumPy reference to
rounding). Like subli_backend.py, this module only adds the engine's sources, ctypes Params,
buffer layout and dispatch plan as Specs of the shared Metal / CPU backend (backends.py).

    from . import hyb_backend as hb
    bk = hb.make_backend("auto", log=say)     # the CPU build (Metal: "metal", or DAMSAFETY_HYB_METAL=1)
    real = hb.real_dtype(bk)                  # float32 on Metal, float64 on the CPU build
"""
import ctypes
import os
import sys

import numpy as np

from . import backends as be

HERE = os.path.dirname(os.path.abspath(__file__))
HYB_KERNEL_SOURCE = os.path.join(HERE, "kernels_hyb.metal")
HYB_CPU_SOURCE = os.path.join(HERE, "cpu_kernels_hyb.cpp")
HYB_CPU_SOURCE_F32 = os.path.join(HERE, "cpu_kernels_hyb_f32.cpp")
HYB_KERNELS = ("k_rows_hyb", "k_begin_hyb", "k_faces_hyb", "k_scale_hyb", "k_limit_hyb",
               "k_cont_hyb", "k_end_hyb", "k_record_hyb")

# words of the state buffer (kernels_hyb.metal HS_*)
(HS_T, HS_DT, HS_VIN, HS_VOUT, HS_STEPS, HS_MINDT, HS_LASTDT, HS_QIN, HS_QOUT, HS_STOP,
 HS_CFLMIN) = range(11)
HS_WORDS = 16
# rem_snap / rem_mass when there is no such event (the kernels test < 1e30)
NO_EVENT = 1.0e35
# buffer index of Params (after the 22 buffers)
N_BUFFERS = 22

_UINTS = ("nx", "ny", "n_src", "free_mask", "fric2d", "physical", "cfl_legacy", "r0", "c0", "wr",
          "wc", "pad0")
_REALS = ("dx", "dy", "g", "h_dry", "vel_min", "dry_m", "maxh", "theta", "fr_low", "fr_high",
          "cfl", "dt_max", "p73", "p13", "arr_thresh", "t0", "rem_sim", "rem_snap", "rem_mass")


class HybParams64(ctypes.Structure):
    """struct Params of kernels_hyb.metal in the CPU build (hreal = double)."""
    _fields_ = [(n, ctypes.c_uint32) for n in _UINTS] + [(n, ctypes.c_double) for n in _REALS]


class HybParams32(ctypes.Structure):
    """struct Params of kernels_hyb.metal on the GPU and in the float CPU build (hreal = float)."""
    _fields_ = [(n, ctypes.c_uint32) for n in _UINTS] + [(n, ctypes.c_float) for n in _REALS]


def hyb_buffer_layout(ny, nx, n_src, n_values, real=np.float64):
    """[(name, dtype, count)] in the order of kernels_hyb.metal's buffer indices 0..21."""
    cells = ny * nx
    xf, yf = ny * (nx + 1), (ny + 1) * nx
    f, u = real, np.uint32
    return [("z", f, cells), ("n", f, cells), ("h", f, cells), ("qx", f, xf), ("qy", f, yf),
            ("qxn", f, xf), ("qyn", f, yf), ("vxf", f, xf), ("vyf", f, yf), ("scl", f, cells),
            ("ok", np.uint8, cells), ("hmax", f, cells), ("tmax", f, cells), ("arr", f, cells),
            ("vmax", f, cells), ("hvmax", f, cells), ("rowr", f, 2 * ny),
            ("s_cell", u, n_src), ("ser_off", u, n_src + 1), ("ser_t", f, n_values),
            ("ser_q", f, n_values), ("st", f, HS_WORDS)]


def _hyb_plan(p):
    one = (1, 1, 1)
    faces = (int(p.wc) + 1, int(p.wr) + 1, 1)
    cells = (int(p.wc), int(p.wr), 1)
    return [("k_rows_hyb", (1, max(int(p.wr), 1), 1)), ("k_begin_hyb", one),
            ("k_faces_hyb", faces), ("k_scale_hyb", (max(cells[0], 1), max(cells[1], 1), 1)),
            ("k_limit_hyb", faces), ("k_cont_hyb", (max(cells[0], 1), max(cells[1], 1), 1)),
            ("k_end_hyb", one), ("k_record_hyb", faces)]


WINDOW_ENV = "DAMSAFETY_HYB_WINDOW"


def window_wanted():
    """DAMSAFETY_HYB_WINDOW=0 runs every cell every step (the same numbers, slower)."""
    return os.environ.get(WINDOW_ENV, "1").strip().lower() not in ("0", "no", "false", "off")


def wet_window(h, qx, qy, src_cells, margin):
    """(r0, c0, wr, wc): the rows / columns holding water, touching a face that carries water, or
    holding a source, grown by margin cells and clipped to the grid. (0, 0, 0, 0) when none."""
    ny, nx = h.shape
    act = h > 0.0
    fx = qx != 0.0
    act |= fx[:, :-1] | fx[:, 1:]
    fy = qy != 0.0
    act |= fy[:-1, :] | fy[1:, :]
    for j, i in src_cells:
        act[j, i] = True
    rows = np.flatnonzero(act.any(axis=1))
    if rows.size == 0:
        return 0, 0, 0, 0
    cols = np.flatnonzero(act.any(axis=0))
    r0 = max(int(rows[0]) - margin, 0)
    r1 = min(int(rows[-1]) + margin + 1, ny)
    c0 = max(int(cols[0]) - margin, 0)
    c1 = min(int(cols[-1]) + margin + 1, nx)
    return r0, c0, r1 - r0, c1 - c0


# CPU, double (the default off a Mac GPU)
HYB_SPEC = be.Spec("hyb", HYB_KERNEL_SOURCE, be.SHIM, HYB_CPU_SOURCE, HYB_KERNELS, HybParams64,
                   _hyb_plan)
# Metal GPU and the float CPU build: float Params and buffers
HYB_SPEC_F32 = be.Spec("hybf", HYB_KERNEL_SOURCE, be.SHIM, HYB_CPU_SOURCE_F32, HYB_KERNELS,
                       HybParams32, _hyb_plan)
HYB_SPEC_F32.extra_sources = (HYB_CPU_SOURCE,)

F32_ENV = "DAMSAFETY_HYB_F32"


def f32_wanted():
    """DAMSAFETY_HYB_F32=1: the CPU build in float (the GPU's arithmetic), for tests."""
    return os.environ.get(F32_ENV, "").strip().lower() in ("1", "yes", "true", "on")


METAL_ENV = "DAMSAFETY_HYB_METAL"


def metal_auto():
    """Whether 'auto' tries the Mac's GPU first. Off until the Metal build has been checked on a
    Mac against the CPU build (Boann 8.4.0 was written and tested on Linux, where only the C++
    build runs); DAMSAFETY_HYB_METAL=1 turns it on, and --backend metal always asks for it."""
    return os.environ.get(METAL_ENV, "").strip().lower() in ("1", "yes", "true", "on")


def make_backend(which="auto", log=None):
    """'metal', 'cpu' or 'auto'. 'auto' is the CPU build (on a Mac too, unless
    DAMSAFETY_HYB_METAL=1, which tries Metal first and falls back to the CPU build). OpenCL is not
    built for HYB. DAMSAFETY_MF_BACKEND overrides 'auto', as for the other engines."""
    which = (which or "auto").lower()
    if which == "auto":
        which = os.environ.get("DAMSAFETY_MF_BACKEND", "auto").lower()
    if which == "opencl":
        raise be.BackendError("HYB has no OpenCL build; use --backend cpu (or metal on a Mac)")
    if which == "metal":
        return be.MetalBackend(HYB_SPEC_F32, log)
    cpu_spec = HYB_SPEC_F32 if f32_wanted() else HYB_SPEC
    if which == "cpu":
        return be.CpuBackend(cpu_spec, log)
    if sys.platform == "darwin" and metal_auto():
        try:
            return be.MetalBackend(HYB_SPEC_F32, log)
        except be.BackendError as e:
            if log:
                log("Metal not used ({}); the CPU build runs instead.".format(e))
    return be.CpuBackend(cpu_spec, log)


def real_dtype(backend):
    """The kernels' float type for this backend's spec."""
    return np.float32 if backend.spec.params_cls is HybParams32 else np.float64
