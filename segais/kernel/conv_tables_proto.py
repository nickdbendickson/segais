"""Standalone per-face conveyance table prototype (depth-based levels).

Not yet wired into the NIT kernels. Built once at setup; linear interpolation at
runtime reproduces the per-step sub-edge conveyance sum that ``face_discharge`` now
recomputes every step (``A = sum d`` and ``K = sum d^(5/3)`` over a face's r sub-edges).
Keyed on a single face water level ``z``; for the "subedge" face rule that level is
``min(eta_L, eta_R)``, so a lookup reproduces that rule's conveyance exactly at the
stored levels.

Why depth-based, per face (the fix over the first spike, 2026-12-04)
-------------------------------------------------------------------
``sum d^(5/3)`` is convex in the water level ``z``, so linear interpolation between
stored levels OVER-estimates it. A single global, evenly-spaced level vector spanning
the whole bed range (the earlier spike) puts almost no nodes where the real face
levels sit -- just above each face's own invert -- so on a real run the over-estimate
lands exactly on the faces that carry flow: a flow-weighted conveyance error of >100 %
on the Soukup ravine. Anchoring the levels at each face's own minimum sub-edge bed and
spacing them in depth (mildly dense near the invert, extending past the deepest water
the deck will see) puts the nodes where the water is. On the same ravine run that drops
the flow-weighted error to ~2 %. See ``tests/test_conv_tables_proto.py``.

The levels are therefore a 2-D array ``(n_faces, n_levels)`` -- one depth ladder per
face -- not a shared 1-D vector.
"""
from __future__ import annotations

import time
import numpy as np


def build_face_tables(faces: np.ndarray, n_levels: int = 32,
                      depth_pad: float = 10.0, power: float = 1.5) -> dict:
    """Build per-face conveyance tables.

    faces     : (n_faces, r) sub-edge bed elevations for each face.
    n_levels  : nodes per face (default 32).
    depth_pad : how far above a face's deepest sub-edge bed the ladder reaches (m).
                Set it from the deepest water the deck will see; the ladder must cover
                the working depth or the top segment extrapolates a convex curve.
    power     : depth-ladder exponent. 1 = even in depth; >1 packs nodes toward the
                invert where the curvature is sharpest. 1.5 is a good default.

    Levels for face f are  z0_f + (spread_f + depth_pad) * (k/(n_levels-1))**power,
    with z0_f = min bed, spread_f = max bed - min bed. Returns the levels and the three
    stored sums, each (n_faces, n_levels).
    """
    faces = np.asarray(faces, float)
    if faces.ndim != 2:
        raise ValueError("faces must be (n_faces, r)")
    n_faces, r = faces.shape
    z0 = faces.min(axis=1)
    dmax = (faces.max(axis=1) - z0) + float(depth_pad)
    frac = (np.arange(n_levels) / (n_levels - 1)) ** float(power)
    levels = z0[:, None] + dmax[:, None] * frac[None, :]        # (n_faces, n_levels)

    S_h = np.empty((n_faces, n_levels))
    S_h53 = np.empty((n_faces, n_levels))
    N_wet = np.empty((n_faces, n_levels), dtype=np.int32)
    for k in range(n_levels):
        d = np.maximum(levels[:, k][:, None] - faces, 0.0)
        S_h[:, k] = d.sum(axis=1)
        S_h53[:, k] = (d ** (5.0 / 3.0)).sum(axis=1)
        N_wet[:, k] = (d > 0.0).sum(axis=1)

    return {
        "levels": levels,
        "S_h": S_h,
        "S_h53": S_h53,
        "N_wet": N_wet,
        "faces": faces,
        "power": float(power),
        "depth_pad": float(depth_pad),
    }


def lookup(table: dict, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear-interpolate (S_h, S_h53, N_wet) at per-face water levels ``z`` (n_faces,).

    Below a face's invert returns zeros. Above the top node the three quantities
    extrapolate along the last segment's slope (the deck should size ``depth_pad`` so
    this is rarely reached; it is a convex under-provision, not a blow-up).
    """
    levels = table["levels"]
    n_faces, n_levels = levels.shape
    z = np.asarray(z, float)
    # per-face lower index: count of nodes at or below z, minus 1
    k = np.clip((levels <= z[:, None]).sum(axis=1) - 1, 0, n_levels - 2)
    ar = np.arange(n_faces)
    z0 = levels[ar, k]
    z1 = levels[ar, k + 1]
    w = np.where(z1 > z0, (z - z0) / (z1 - z0), 0.0)

    def lerp(arr):
        a = arr.astype(float)
        return a[ar, k] + w * (a[ar, k + 1] - a[ar, k])

    Sh = lerp(table["S_h"])
    Sh53 = lerp(table["S_h53"])
    Nw = lerp(table["N_wet"])
    # below invert -> dry
    dry = z <= levels[:, 0]
    Sh[dry] = 0.0
    Sh53[dry] = 0.0
    Nw[dry] = 0.0
    return Sh, Sh53, Nw


def synthetic_deck(nx: int = 300, ny: int = 300, r: int = 4, seed: int = 0):
    """Random sub-edge beds for a real-sized deck."""
    rng = np.random.default_rng(seed)
    faces_x = rng.normal(0.0, 1.0, size=(ny, nx + 1, r))
    faces_y = rng.normal(0.0, 1.0, size=(ny + 1, nx, r))
    return faces_x, faces_y


def time_build_and_lookup(nx: int = 300, ny: int = 300, r: int = 4,
                          n_levels: int = 32, n_lookups: int = 50):
    faces_x, faces_y = synthetic_deck(nx, ny, r)
    n_fx = faces_x.shape[0] * faces_x.shape[1]
    n_fy = faces_y.shape[0] * faces_y.shape[1]

    t0 = time.perf_counter()
    tx = build_face_tables(faces_x.reshape(-1, r), n_levels)
    ty = build_face_tables(faces_y.reshape(-1, r), n_levels)
    build_s = time.perf_counter() - t0

    rng = np.random.default_rng(1)
    zx = rng.uniform(tx["levels"][:, 0], tx["levels"][:, -1])
    zy = rng.uniform(ty["levels"][:, 0], ty["levels"][:, -1])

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
    print("300x300, r=4, 32 levels")
    rr = time_build_and_lookup()
    print(f"  faces: {rr['n_faces']}")
    print(f"  build: {rr['build_s']:.3f} s")
    print(f"  lookup (both directions): {rr['lookup_ms']:.2f} ms")
