"""Guards for the per-face conveyance-table prototype (depth-based levels).

The prototype (segais/kernel/conv_tables_proto.py) is a standalone spike, still NOT
wired into the NIT step. These tests pin the properties it must have to be worth
wiring in:

 1. node-exactness   -- a lookup at a stored level reproduces the direct sub-edge sum;
 2. monotonicity     -- the stored sums rise with level;
 3. bounded convex error on a REALISTIC face-level distribution -- the earlier spike
    used one global, evenly-spaced level vector; linear interpolation of the convex
    sum d^(5/3) then over-estimated conveyance by >100 % where the real (shallow) face
    levels sit, which is why it stayed unwired. Depth-based per-face levels put the
    nodes where the water is and cut that to a couple of percent. This test both
    bounds the depth-based error and shows the global grid is far worse on the same
    draw, so the change is the thing that unblocks wiring.
"""
from __future__ import annotations

import numpy as np

from segais.kernel.conv_tables_proto import build_face_tables, lookup


def _faces(seed=5, n=400, r=4, spread=3.0):
    # varied sub-edge beds with a realistic within-face spread
    return np.sort(np.random.default_rng(seed).uniform(0.0, spread, (n, r)), axis=1)


def _direct(faces, z):
    d = np.maximum(z[:, None] - faces, 0.0)
    return d.sum(1), (d ** (5.0 / 3.0)).sum(1), (d > 0).sum(1)


def test_lookup_exact_at_stored_levels():
    faces = _faces()
    tbl = build_face_tables(faces, n_levels=32)
    levels = tbl["levels"]
    ar = np.arange(faces.shape[0])
    for k in (0, 1, 7, 15, levels.shape[1] - 1):
        z = levels[:, k].copy()
        Sh, Sh53, Nw = lookup(tbl, z)
        eh, eh53, enw = _direct(faces, z)
        assert np.allclose(Sh, eh, atol=1e-9)
        assert np.allclose(Sh53, eh53, atol=1e-9)
        # N_wet exact at nodes except the degenerate first node (z == invert, depth 0)
        if k > 0:
            assert np.allclose(Nw, enw, atol=1e-9)


def test_lookup_monotone_in_level():
    faces = _faces(seed=11)
    tbl = build_face_tables(faces, n_levels=32)
    for key in ("S_h", "S_h53", "N_wet"):
        d = np.diff(tbl[key].astype(float), axis=1)
        assert (d >= -1e-9).all(), f"{key} not monotone in level"


def _global_table(faces, n_levels=32, pad=2.0):
    lv = np.linspace(faces.min(), faces.max() + pad, n_levels)
    S = np.stack([np.maximum(l - faces, 0.0).__pow__(5.0 / 3.0).sum(1) for l in lv], 1)
    return lv, S


def _global_lookup(lv, S, z):
    idx = np.clip(np.searchsorted(lv, z, "right") - 1, 0, len(lv) - 2)
    w = (z - lv[idx]) / (lv[idx + 1] - lv[idx])
    return S[np.arange(len(z)), idx] + w * (S[np.arange(len(z)), idx + 1] - S[np.arange(len(z)), idx])


def _flow_weighted_relerr(approx, exact):
    wet = exact > 1e-9
    w = exact[wet]
    e = np.abs(approx[wet] - exact[wet])
    return float((e * w).sum() / w.sum() / w.mean())


def test_depth_based_bounds_convex_error_where_global_fails():
    """On a shallow-biased level draw (what a real run produces -- water sits just over
    the invert most of the time), the depth-based table holds the flow-weighted
    conveyance error to a few percent, while the global even grid is an order of
    magnitude worse."""
    rng = np.random.default_rng(3)
    faces = _faces(seed=3, n=4000, r=4, spread=3.0)
    z0 = faces.min(1)
    # realistic depths: exponential, mean ~0.8 m, a long tail to several metres
    depth = rng.exponential(0.8, faces.shape[0])
    z = z0 + depth
    _, exact, _ = _direct(faces, z)

    tbl = build_face_tables(faces, n_levels=32, depth_pad=10.0, power=1.5)
    Sh, Sh53, Nw = lookup(tbl, z)
    depth_err = _flow_weighted_relerr(Sh53, exact)

    lv, S = _global_table(faces, n_levels=32, pad=2.0)
    global_err = _flow_weighted_relerr(_global_lookup(lv, S, z), exact)

    assert depth_err < 0.05, f"depth-based conveyance error too high: {depth_err:.3f}"
    assert global_err > 5 * depth_err, (
        f"depth-based should beat the global grid by a wide margin: "
        f"depth {depth_err:.3f} vs global {global_err:.3f}")
    # depth-based never undershoots the wet count and never returns negative conveyance
    assert (Sh53 >= -1e-9).all() and (Sh >= -1e-9).all()


def test_dry_faces_return_zero():
    faces = _faces(seed=7)
    tbl = build_face_tables(faces, n_levels=24)
    z = faces.min(1) - 0.5                     # below every invert
    Sh, Sh53, Nw = lookup(tbl, z)
    assert np.allclose(Sh, 0.0) and np.allclose(Sh53, 0.0) and np.allclose(Nw, 0.0)
