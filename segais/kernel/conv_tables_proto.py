"""Standalone per-face conveyance table prototype.

Not wired into the NIT kernels. Built once at setup; linear interpolation
at runtime. Measures build cost and a synthetic per-step lookup cost
that a full NIT step would see.
"""
from __future__ import annotations

import time
import numpy as np


def build_face_tables(faces: np.ndarray, n_levels: int = 24,
                      z_pad: float = 2.0) -> dict:
    """Build tables for one set of faces.

    faces : (n_faces, r) sub-edge bed elevations
    Returns dict of levels and the three stored sums.
    """
    z_min = float(faces.min())
    z_max = float(faces.max()) + z_pad
    levels = np.linspace(z_min, z_max, n_levels)

    n_faces, r = faces.shape
    S_h = np.zeros((n_faces, n_levels))
    S_h53 = np.zeros((n_faces, n_levels))
    N_wet = np.zeros((n_faces, n_levels), dtype=np.int32)

    for k, z in enumerate(levels):
        d = np.maximum(z - faces, 0.0)
        S_h[:, k] = d.sum(axis=1)
        S_h53[:, k] = (d ** (5.0 / 3.0)).sum(axis=1)
        N_wet[:, k] = (d > 0).sum(axis=1)

    return {
        "levels": levels,
        "S_h": S_h,
        "S_h53": S_h53,
        "N_wet": N_wet,
        "z_min": z_min,
        "z_max": z_max,
    }


def lookup(table: dict, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear interpolate the three quantities at face levels z.

    z : (n_faces,) 
    Above the top level the depth sums continue linearly; the power
    is extrapolated with a short linear segment (simple stand-in for
    the SFINCS uv_ffit form).
    """
    levels = table["levels"]
    n_levels = len(levels)
    # clip into the table range for the base interpolation
    zc = np.clip(z, levels[0], levels[-1])
    # find lower index
    idx = np.searchsorted(levels, zc, side="right") - 1
    idx = np.clip(idx, 0, n_levels - 2)
    z0 = levels[idx]
    z1 = levels[idx + 1]
    w = (zc - z0) / (z1 - z0 + 1e-30)

    def lerp(arr):
        a0 = arr[np.arange(len(z)), idx]
        a1 = arr[np.arange(len(z)), idx + 1]
        return a0 + w * (a1 - a0)

    Sh = lerp(table["S_h"])
    Sh53 = lerp(table["S_h53"])
    Nw = lerp(table["N_wet"].astype(float))

    # simple extrapolation above top
    above = z > levels[-1]
    if np.any(above):
        dz = z[above] - levels[-1]
        # last two levels for slope
        dz_tab = levels[-1] - levels[-2]
        dSh = (table["S_h"][:, -1] - table["S_h"][:, -2]) / dz_tab
        dSh53 = (table["S_h53"][:, -1] - table["S_h53"][:, -2]) / dz_tab
        Sh[above] = table["S_h"][above, -1] + dSh[above] * dz
        Sh53[above] = table["S_h53"][above, -1] + dSh53[above] * dz
        Nw[above] = table["N_wet"][above, -1]
    return Sh, Sh53, Nw


def synthetic_deck(nx: int = 300, ny: int = 300, r: int = 4, seed: int = 0):
    """Random sub-edge beds for a real-sized deck."""
    rng = np.random.default_rng(seed)
    # x-faces: (ny, nx+1, r)
    faces_x = rng.normal(0.0, 1.0, size=(ny, nx + 1, r))
    faces_y = rng.normal(0.0, 1.0, size=(ny + 1, nx, r))
    return faces_x, faces_y


def time_build_and_lookup(nx: int = 300, ny: int = 300, r: int = 4,
                          n_levels: int = 24, n_lookups: int = 50):
    faces_x, faces_y = synthetic_deck(nx, ny, r)
    n_fx = faces_x.shape[0] * faces_x.shape[1]
    n_fy = faces_y.shape[0] * faces_y.shape[1]

    t0 = time.perf_counter()
    tx = build_face_tables(faces_x.reshape(-1, r), n_levels)
    ty = build_face_tables(faces_y.reshape(-1, r), n_levels)
    build_s = time.perf_counter() - t0

    # random face levels in the table range
    rng = np.random.default_rng(1)
    zx = rng.uniform(tx["z_min"], tx["z_max"] + 1.0, size=n_fx)
    zy = rng.uniform(ty["z_min"], ty["z_max"] + 1.0, size=n_fy)

    t0 = time.perf_counter()
    for _ in range(n_lookups):
        lookup(tx, zx)
        lookup(ty, zy)
    lookup_s = (time.perf_counter() - t0) / n_lookups

    return {
        "n_faces": n_fx + n_fy,
        "n_levels": n_levels,
        "build_s": build_s,
        "lookup_ms": lookup_s * 1000.0,
    }


if __name__ == "__main__":
    print("300x300, r=4, 24 levels")
    r = time_build_and_lookup()
    print(f"  faces: {r['n_faces']}")
    print(f"  build: {r['build_s']:.3f} s")
    print(f"  lookup (both directions): {r['lookup_ms']:.2f} ms")
