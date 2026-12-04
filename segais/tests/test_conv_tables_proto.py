"""Node-exactness and monotonicity guards for the conveyance-table prototype.

The prototype (segais/kernel/conv_tables_proto.py) is a standalone spike and is
NOT wired into the NIT step. These guards pin the one property it must have to be
worth wiring in later -- a lookup at a stored level reproduces the direct sub-edge
sum exactly -- and record the inter-node behaviour that currently blocks it: with a
single global level vector spanning the whole bed range, linear interpolation of the
convex depth^(5/3) sum OVER-estimates conveyance between nodes, and the error is
unbounded just above the wetting front (true conveyance there is ~0). That is why the
table stays unwired until the levels are depth-based, per face.
"""
from __future__ import annotations

import numpy as np

from segais.kernel.conv_tables_proto import build_face_tables, lookup


def _faces(seed=5, n=400, r=4):
    return np.random.default_rng(seed).normal(0.0, 1.0, (n, r))


def test_lookup_exact_at_stored_levels():
    faces = _faces()
    tbl = build_face_tables(faces, n_levels=24)
    levels = tbl["levels"]
    for k in (0, 1, 7, 12, len(levels) - 1):
        z = np.full(faces.shape[0], levels[k])
        Sh, Sh53, Nw = lookup(tbl, z)
        d = np.maximum(levels[k] - faces, 0.0)
        assert np.max(np.abs(Sh - d.sum(axis=1))) < 1e-10
        assert np.max(np.abs(Sh53 - (d ** (5.0 / 3.0)).sum(axis=1))) < 1e-10
        assert np.array_equal(np.rint(Nw), (d > 0).sum(axis=1))


def test_lookup_monotone_in_level():
    """Both sums are non-decreasing as the face level rises (deeper -> more conveyance)."""
    faces = _faces(seed=6)
    tbl = build_face_tables(faces, n_levels=24)
    zs = np.linspace(tbl["z_min"], tbl["z_max"] + 1.0, 60)
    prev_h = prev_h53 = None
    for z in zs:
        Sh, Sh53, _ = lookup(tbl, np.full(faces.shape[0], z))
        th, th53 = Sh.sum(), Sh53.sum()
        if prev_h is not None:
            assert th >= prev_h - 1e-9
            assert th53 >= prev_h53 - 1e-9
        prev_h, prev_h53 = th, th53


def test_internode_interp_overestimates_convex_conveyance():
    """Guard the known limitation: between nodes, linear interp of the convex
    depth^(5/3) sum is an OVER-estimate (chord above the curve), so the table must
    not be treated as exact conveyance until the levels are depth-based."""
    faces = _faces(seed=7)
    tbl = build_face_tables(faces, n_levels=24)
    levels = tbl["levels"]
    mids = 0.5 * (levels[:-1] + levels[1:])
    worst = 0.0
    for zm in mids:
        _, Sh53, _ = lookup(tbl, np.full(faces.shape[0], zm))
        true = (np.maximum(zm - faces, 0.0) ** (5.0 / 3.0)).sum(axis=1)
        m = true > 1e-9
        if m.any():
            # interpolated conveyance is >= the true convex value (no under-shoot)
            assert np.min(Sh53[m] - true[m]) > -1e-9
            worst = max(worst, float(np.max((Sh53[m] - true[m]) / true[m])))
    assert worst > 0.0  # the over-estimate is real, not negligible


if __name__ == "__main__":
    test_lookup_exact_at_stored_levels()
    test_lookup_monotone_in_level()
    test_internode_interp_overestimates_convex_conveyance()
    print("conv-table guards passed")
