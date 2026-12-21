"""NIT CPU backend.

Compiles cpu_kernels_nit.cpp (OpenMP) on first use and exposes nit_step_cpu
via ctypes. Used by the CLI when --solver nit --backend cpu.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from .nit_tables import zmean
from .._limits import check_grid_index_safe

HERE = Path(__file__).resolve().parent
SRC = HERE / "cpu_kernels_nit.cpp"
_LIB = None


def _build():
    """Compile cpu_kernels_nit.cpp once per source/compiler (cached in ~/.cache/segais).

    Uses the same compiler and OpenMP detection as the core build, so Apple clang with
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
        [ctypes.POINTER(ctypes.c_double)] * 11
        + [ctypes.c_int] * 4
        + [ctypes.c_double] * 4
        + [ctypes.c_int] * 2
        + [ctypes.c_double]          # froude_max
        + [ctypes.c_int]             # advection
        + [ctypes.POINTER(ctypes.c_double), ctypes.c_int]   # strip: fine blocks, r
        + [ctypes.c_double, ctypes.c_int, ctypes.c_int,       # thin_cap, fric_seed, gate on
           ctypes.c_double, ctypes.c_double, ctypes.c_double,  # gate lo, hi, theta_min
           ctypes.c_double]                                     # thin_slope
    )
    lib.nit_step_cpu.restype = ctypes.c_int
    lib.nit_speed_cpu.argtypes = (
        [ctypes.POINTER(ctypes.c_double)] * 9
        + [ctypes.c_int] * 4
        + [ctypes.c_double] * 3
        + [ctypes.c_int]
        + [ctypes.c_double] * 3
        + [ctypes.POINTER(ctypes.c_double)]
        + [ctypes.POINTER(ctypes.c_double), ctypes.c_int]   # strip: fine blocks, r
    )
    lib.nit_speed_cpu.restype = ctypes.c_double
    P = ctypes.POINTER(ctypes.c_double)
    lib.nit_track_cpu.argtypes = [P, P, P, ctypes.c_long, ctypes.c_double, ctypes.c_double,
                                  P, P, P, P, P, P]
    lib.nit_track_cpu.restype = ctypes.c_double
    _LIB = lib
    return lib


def prepare() -> None:
    """Compile (or load the cached) kernel now, so a missing compiler or a failed build
    surfaces here instead of at the first nit_step_cpu / nit_speed_cpu call. Raises
    cpu_backend.BackendError when the kernel cannot be built."""
    _build()


def _arrays(tables):
    """Contiguous kernel inputs for a table set, built once and kept on the dict:
    sorted sub-cell levels, faces, lowest sub-cell (zbed) and lowest sub-edge per face."""
    c = tables.get("_cpu")
    if c is not None and c["faces_x"] is tables["faces_x"] and c["s_src"] is tables["s"]:
        return c
    fx, fy = tables["faces_x"], tables["faces_y"]
    ny, nx = tables["s"].shape[:2]
    c = {
        "s_src": tables["s"], "faces_x": fx,
        "s": np.ascontiguousarray(tables["s"].reshape(ny * nx, -1), dtype=np.float64),
        "fx": np.ascontiguousarray(fx, dtype=np.float64),
        "fy": np.ascontiguousarray(fy, dtype=np.float64),
        "zbed": np.ascontiguousarray(tables["zbed"], dtype=np.float64),
        "zmean": np.ascontiguousarray(zmean(tables), dtype=np.float64),
        "fxmin": np.ascontiguousarray(fx.min(axis=-1), dtype=np.float64),
        "fymin": np.ascontiguousarray(fy.min(axis=-1), dtype=np.float64),
    }
    db = tables.get("dem_blocks")
    if db is not None:
        c["blocks"] = np.ascontiguousarray(db, dtype=np.float64)
        c["r"] = int(tables.get("r", db.shape[-1]))
    else:
        c["blocks"] = np.zeros(1, dtype=np.float64)   # dummy; the strip rules need dem_blocks
        c["r"] = int(tables.get("r", 1))
    tables["_cpu"] = c
    return c


FACE_RULE_CODE = {"subedge": 0, "sill": 1, "slope": 2, "strip": 3, "strip_lin": 4}
FRICTION_CODE = {"compound": 0, "mean": 1}


def nit_step_cpu(eta, qx, qy, tables, dt, n=0.05, face_rule="slope", friction="compound",
                 froude_max=0.0, advection=False, thin_cap=0.0, fric_seed=False,
                 slope_gate=None, theta_min=0.0, thin_slope=0.0):
    """One NIT step on the CPU kernel. Updates eta, qx, qy in place.

    n is a scalar or a coarse-grid Manning field. face_rule, friction, froude_max and
    advection as in engine_nit_ref.nit_step; advection adds the convective term d(qu)/dx
    and reproduces the numpy advection path to rounding (off = bit-identical to the plain
    kernel). thin_cap, fric_seed, slope_gate and theta_min are the experimental face
    fixes of engine_nit_ref.nit_step (off by default, bit-identical when off).
    """
    if face_rule not in FACE_RULE_CODE:
        raise ValueError(f"face rule must be one of {tuple(FACE_RULE_CODE)}, not {face_rule!r}")
    if friction not in FRICTION_CODE:
        raise ValueError(f"friction must be one of {tuple(FRICTION_CODE)}, not {friction!r}")
    if face_rule in ("strip", "strip_lin") and tables.get("dem_blocks") is None:
        raise ValueError("the 'strip' face rules need the fine DEM blocks (build_tables with z_fine)")
    lib = _build()
    ny, nx = eta.shape
    check_grid_index_safe(ny, nx)
    c = _arrays(tables)
    s, fx, fy = c["s"], c["fx"], c["fy"]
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
        c["zbed"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c["zmean"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c["fxmin"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c["fymin"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ny, nx, s.shape[1], fx.shape[-1],
        float(tables["dx"]), float(tables["dx_fine"]), float(tables["asub"]),
        float(dt), FACE_RULE_CODE[face_rule], FRICTION_CODE[friction],
        float(froude_max), int(bool(advection)),
        c["blocks"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)), c["r"],
        float(thin_cap), int(bool(fric_seed)), int(slope_gate is not None),
        float(slope_gate[0]) if slope_gate is not None else 0.0,
        float(slope_gate[1]) if slope_gate is not None else 0.0,
        float(theta_min), float(thin_slope),
    )
    if eta_c is not eta:
        eta[...] = eta_c
    if qx_c is not qx:
        qx[...] = qx_c
    if qy_c is not qy:
        qy[...] = qy_c
    return eta, qx, qy


def nit_speed_cpu(eta, qx, qy, tables, face_rule="slope"):
    """(cell speed field, largest storage rate): engine_nit_ref.cell_speed and
    storage_rate from the compiled kernel, in one pass."""
    from .engine_nit_ref import H_CAP, H_DRY, H_VEL
    if face_rule not in FACE_RULE_CODE:
        raise ValueError(f"face rule must be one of {tuple(FACE_RULE_CODE)}, not {face_rule!r}")
    lib = _build()
    ny, nx = eta.shape
    check_grid_index_safe(ny, nx)
    P = ctypes.POINTER(ctypes.c_double)
    c = _arrays(tables)
    s, fx, fy = c["s"], c["fx"], c["fy"]
    e = np.ascontiguousarray(eta, dtype=np.float64)
    a = np.ascontiguousarray(qx, dtype=np.float64)
    b = np.ascontiguousarray(qy, dtype=np.float64)
    v = np.zeros((ny, nx))
    rate = lib.nit_speed_cpu(
        e.ctypes.data_as(P), a.ctypes.data_as(P), b.ctypes.data_as(P), s.ctypes.data_as(P),
        fx.ctypes.data_as(P), fy.ctypes.data_as(P), c["fxmin"].ctypes.data_as(P),
        c["fymin"].ctypes.data_as(P), c["zmean"].ctypes.data_as(P), ny, nx, s.shape[1],
        fx.shape[-1], float(tables["dx"]), float(tables["dx_fine"]), float(tables["asub"]),
        FACE_RULE_CODE[face_rule], H_VEL, H_CAP, H_DRY, v.ctypes.data_as(P),
        c["blocks"].ctypes.data_as(P), c["r"])
    return v, float(rate)


def nit_track_cpu(eta, zbed, vcell, t, arr_depth, h, h_max, t_max, t_arr, vel_max):
    """Run-loop bookkeeping in one compiled pass; the arrays h .. vel_max are updated in
    place and must be C-contiguous float64. Returns (largest depth, largest cell speed).

    h = max(eta - zbed, 0); where h > h_max: h_max = h, t_max = t; where t_arr < 0 and
    h > arr_depth: t_arr = t; vel_max = max(vel_max, vcell).
    """
    lib = _build()
    P = ctypes.POINTER(ctypes.c_double)
    out = (h, h_max, t_max, t_arr, vel_max)
    for a in out:
        if not (a.flags.c_contiguous and a.dtype == np.float64):
            raise ValueError("tracking arrays must be C-contiguous float64")
    e = np.ascontiguousarray(eta, dtype=np.float64)
    z = np.ascontiguousarray(zbed, dtype=np.float64)
    v = np.ascontiguousarray(vcell, dtype=np.float64)
    vmax = ctypes.c_double(0.0)
    hbig = lib.nit_track_cpu(e.ctypes.data_as(P), z.ctypes.data_as(P), v.ctypes.data_as(P),
                             e.size, float(t), float(arr_depth),
                             *[a.ctypes.data_as(P) for a in out], ctypes.byref(vmax))
    return float(hbig), float(vmax.value)
