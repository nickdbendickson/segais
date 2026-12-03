"""NIT face rule and face friction (2026-12-03 change).

The per-sub-edge rule is the default, equals the flood-fill trace, and lets a slot convey
where the higher-sill rule keeps the face shut. Compound friction gives the steady
discharge K sqrt(S) / n from the summed sub-edge conveyance. The compiled kernel matches
the NumPy reference for every rule and friction."""
import shutil

import numpy as np
import pytest

from segais.kernel.engine_nit_ref import face_discharge, nit_step
from segais.kernel.nit_connectivity import face_depths
from segais.kernel.nit_tables import build_tables

HAVE_CXX = any(shutil.which(c) for c in ("c++", "g++", "clang++"))


def _random_state(seed=3, r=4, ny=3, nx=4):
    rng = np.random.default_rng(seed)
    dem = rng.uniform(0.0, 2.0, (ny * r, nx * r))
    tables = build_tables(dem, r=r, dx_fine=1.0)
    eta = tables["zbed"] + rng.uniform(0.0, 1.5, (ny, nx))
    qx = rng.normal(0.0, 0.1, (ny, nx + 1))
    qy = rng.normal(0.0, 0.1, (ny + 1, nx))
    qx[:, 0] = qx[:, -1] = 0.0
    qy[0, :] = qy[-1, :] = 0.0
    return tables, eta, qx, qy


def test_face_depths_rules():
    faces = np.array([0.0, 3.0, 3.0, 3.0])
    assert np.allclose(face_depths(1.0, 0.0, faces), [1.0, 0.0, 0.0, 0.0])
    assert np.allclose(face_depths(1.0, 0.0, faces, "sill"), 0.0)
    assert np.allclose(face_depths(4.0, 0.0, faces, "sill"), [4.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        face_depths(1.0, 0.0, faces, "highest")


def test_path_trace_equals_subedge_rule():
    tables, eta, qx, qy = _random_state()
    a = nit_step(eta, qx, qy, tables, dt=0.5, path=True)
    b = nit_step(eta, qx, qy, tables, dt=0.5)
    for u, v in zip(a, b):
        assert np.allclose(u, v, rtol=0, atol=1e-12)


@pytest.mark.parametrize("friction", ["compound", "mean"])
def test_steady_face_discharge(friction):
    """Iterate the face update to steady state on a face wet over one sub-edge in four."""
    d = np.array([1.0, 0.0, 0.0, 0.0])
    n, s, dx = 0.04, -1e-3, 4.0
    q = 0.0
    for _ in range(2000):
        q = face_discharge(d, q, s, n, 5.0, dx, 1.0, friction=friction)
    h = 0.25
    k = 0.25                                       # sum d^(5/3) dx_fine / dx
    want = (k if friction == "compound" else h ** (5.0 / 3.0)) * np.sqrt(-s) / n
    assert q == pytest.approx(want, rel=1e-6)
    if friction == "compound":                     # the mean-depth form under-conveys by f^(2/3)
        assert want / (h ** (5.0 / 3.0) * np.sqrt(-s) / n) == pytest.approx(0.25 ** (-2.0 / 3.0))


def test_full_face_frictions_agree():
    """With every sub-edge equally deep both friction forms are the same."""
    d = np.full(4, 0.7)
    a = face_discharge(d, 0.3, -2e-3, 0.05, 1.0, 4.0, 1.0, friction="compound")
    b = face_discharge(d, 0.3, -2e-3, 0.05, 1.0, 4.0, 1.0, friction="mean")
    assert a == pytest.approx(b, rel=1e-12)


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
@pytest.mark.parametrize("face_rule", ["subedge", "sill"])
@pytest.mark.parametrize("friction", ["compound", "mean"])
def test_compiled_matches_reference(face_rule, friction):
    from segais.kernel.nit_backend import nit_step_cpu
    tables, eta, qx, qy = _random_state(seed=11)
    ref = nit_step(eta, qx, qy, tables, dt=0.5, n=0.04, face_rule=face_rule, friction=friction)
    cpu = nit_step_cpu(eta.copy(), qx.copy(), qy.copy(), tables, 0.5, n=0.04,
                       face_rule=face_rule, friction=friction)
    for u, v in zip(ref, cpu):
        assert np.array_equal(u, v)          # bit-identical


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
def test_compiled_rejects_unknown_rule():
    from segais.kernel.nit_backend import nit_step_cpu
    tables, eta, qx, qy = _random_state()
    with pytest.raises(ValueError):
        nit_step_cpu(eta, qx, qy, tables, 0.5, face_rule="path")
    with pytest.raises(ValueError):
        nit_step_cpu(eta, qx, qy, tables, 0.5, friction="sridharan")


def test_exact_inversion_round_trip():
    """eta from volume is exact: V(eta(V)) == V to round-off, below and above the top level."""
    from segais.kernel.nit_tables import cell_volume, invert_eta, invert_eta_ij
    tables, *_ = _random_state(seed=5)
    rng = np.random.default_rng(1)
    vtop = cell_volume(tables["s"][..., -1], tables)
    for frac in (1e-6, 0.01, 0.3, 0.999, 1.0, 2.5):
        V = vtop * frac * rng.uniform(0.9, 1.0, vtop.shape)
        eta = invert_eta(V, tables)
        assert np.allclose(cell_volume(eta, tables), V, rtol=1e-12, atol=1e-12)
        for (j, i), v in np.ndenumerate(V):
            assert invert_eta_ij(float(v), j, i, tables) == eta[j, i]
    assert np.array_equal(invert_eta(np.zeros_like(vtop), tables), tables["zbed"])
