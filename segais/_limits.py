"""Shared bounds checks for the native (ctypes) backends.

The compiled cores index their flat cell/face arrays with 32-bit ``int``
arithmetic. On a grid large enough that an index product exceeds ``INT_MAX``
the arithmetic wraps and the kernel reads/writes out of bounds silently, which
is exactly the kind of fault that corrupts a result without raising. These
guards turn that into a clear, early Python error. Current suite grids
(~1e8 cells) sit far below the limit (~2.1e9 cells); this only bites at
continental fine-resolution extents, which must be tiled.
"""
from __future__ import annotations

INT32_MAX = 2**31 - 1


def check_grid_index_safe(ny: int, nx: int) -> None:
    """Refuse a grid whose flat cell/face index could overflow a 32-bit int.

    The NIT kernel's sub-grid and face-edge offsets are widened to ``size_t`` in
    ``cpu_kernels_nit.cpp``, so the binding limit is the plain cell/face index,
    whose largest value is ``ny*(nx+1)`` (the x-flux array has ``nx+1`` columns;
    the y-flux array has ``ny+1`` rows). Raise before the native call rather than
    let the C++ wrap.
    """
    ny = int(ny)
    nx = int(nx)
    if ny <= 0 or nx <= 0:
        raise ValueError(f"grid dimensions must be positive, got {ny}x{nx}")
    if ny * (nx + 1) >= INT32_MAX or (ny + 1) * nx >= INT32_MAX:
        raise ValueError(
            f"grid {ny}x{nx} ({ny * nx:,} cells) exceeds the 32-bit index limit of "
            f"the native kernels: ny*(nx+1) must stay below {INT32_MAX:,}. "
            f"Tile the domain into smaller sub-grids."
        )
