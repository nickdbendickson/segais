"""NIT face rule and face friction (2026-12-03 change).

The per-sub-edge rule is the default, equals the flood-fill trace, and lets a slot convey
where the higher-sill rule keeps the face shut. Compound friction gives the steady
discharge K sqrt(S) / n from the summed sub-edge conveyance. The compiled kernel matches
the NumPy reference for every rule and friction."""
import numpy as np
import pytest

from segais.kernel.cpu_backend import find_compiler
from segais.kernel.engine_nit_ref import face_discharge, nit_step
from segais.kernel.nit_connectivity import face_depths
from segais.kernel.nit_tables import build_tables

HAVE_CXX = find_compiler() is not None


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
    b = nit_step(eta, qx, qy, tables, dt=0.5, face_rule="subedge")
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
@pytest.mark.parametrize("face_rule", ["subedge", "sill"])
def test_compiled_dry_skips_are_exact(face_rule):
    """Mostly dry grid with a wet patch, stale discharges on dry faces and one cell below
    its bed: the compiled step, with its dry-face and dry-cell skips, matches the NumPy
    step over several steps; dry cells and dry faces exactly. (A thin face can differ by
    one unit in the last place: std::pow and NumPy's power round d^(5/3) differently.
    That was so before the skips too.)"""
    from segais.kernel.engine_nit_ref import cell_speed, storage_rate
    from segais.kernel.nit_backend import nit_speed_cpu, nit_step_cpu
    tables, eta, qx, qy = _random_state(seed=23, r=4, ny=6, nx=7)
    zb = tables["zbed"]
    eta = zb.copy()
    eta[2:4, 2:4] += 0.9                       # wet patch
    eta[0, 6] = zb[0, 6] - 1e-3                # below its bed
    qx[:, 1:-1] = 0.0
    qy[1:-1, :] = 0.0
    qx[5, 3] = 0.2                             # stale flow on a dry face
    ref = (eta.copy(), qx.copy(), qy.copy())
    cpu = (eta.copy(), qx.copy(), qy.copy())
    for _ in range(5):
        ref = nit_step(*ref, tables, dt=0.5, n=0.04, face_rule=face_rule)
        cpu = nit_step_cpu(*cpu, tables, 0.5, n=0.04, face_rule=face_rule)
        for u, v in zip(ref, cpu):
            assert np.allclose(u, v, rtol=1e-14, atol=1e-18)
        dry = ref[0] <= tables["zbed"]
        assert np.array_equal(ref[0][dry], cpu[0][dry])
        assert np.array_equal(cpu[0][dry], tables["zbed"][dry])
    v, rate = nit_speed_cpu(cpu[0], cpu[1], cpu[2], tables, face_rule)
    assert np.allclose(v, cell_speed(*ref, tables, face_rule), rtol=1e-12, atol=0)
    assert rate == pytest.approx(storage_rate(ref[0], tables, face_rule), rel=1e-12)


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


def test_storage_rate_full_cell_and_channel_cell():
    """A fully wet cell gives the usual sqrt(g h) / dx. A channel that fills a fifth of a
    wide cell stores over a fifth of the plan, so the limit is sqrt(5) times stricter."""
    from segais.kernel.engine_nit_ref import storage_rate, G
    r = 5
    flat = build_tables(np.zeros((r, 2 * r)), r=r, dx_fine=1.0)
    eta = np.array([[1.0, 1.0]])
    assert storage_rate(eta, flat) == pytest.approx(np.sqrt(G * 1.0) / 5.0)
    dem = np.full((r, 2 * r), 2.0)
    dem[2, :] = 0.0                                 # a one-pixel channel along x
    chan = build_tables(dem, r=r, dx_fine=1.0)
    h_f = 1.0 / 5.0                                 # one wet sub-edge of five, 1 m deep
    assert storage_rate(eta, chan) == pytest.approx(np.sqrt(G * h_f / 5.0))


def test_free_edge_drains_through_the_channel_by_its_own_conveyance():
    """The FREE edge uses the outer face's sub-edges, so a channel that fills a fifth of
    the cell drains as a channel, not as a sheet 1/5 as deep."""
    from segais.kernel.engine_nit_ref import free_edge_outflow
    r = 5
    dem = np.full((r, 2 * r), 2.0)
    dem[2, :] = 0.0
    tables = build_tables(dem, r=r, dx_fine=1.0)
    outs = {}
    for fr in ("compound", "mean"):
        eta = np.array([[1.0, 1.0]])
        outs[fr] = free_edge_outflow(eta, {"E": np.array([0.5])}, tables, {"E"}, 0.03, 1.0,
                                     friction=fr)
        d = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        want = face_discharge(d, 0.5, 0.0, 0.03, 1.0, 5.0, 1.0, friction=fr) * 1.0 * 5.0
        assert outs[fr] == pytest.approx(want)
    assert outs["compound"] > outs["mean"]


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
@pytest.mark.parametrize("face_rule", ["subedge", "sill"])
@pytest.mark.parametrize("r", [4, 9])
def test_compiled_speeds_match_reference(face_rule, r):
    from segais.kernel.engine_nit_ref import cell_speed, storage_rate
    from segais.kernel.nit_backend import nit_speed_cpu
    tables, eta, qx, qy = _random_state(seed=13, r=r, ny=5, nx=6)
    v, rate = nit_speed_cpu(eta, qx, qy, tables, face_rule)
    assert np.allclose(v, cell_speed(eta, qx, qy, tables, face_rule), rtol=1e-12, atol=0)
    assert rate == pytest.approx(storage_rate(eta, tables, face_rule), rel=1e-12)


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
def test_compiled_tracking_matches_numpy():
    """The compiled bookkeeping pass gives the run loop's NumPy results exactly."""
    from segais.kernel.engine_nit_ref import depth_from_eta
    from segais.kernel.nit_backend import nit_track_cpu
    tables, eta, *_ = _random_state(seed=17, ny=5, nx=6)
    rng = np.random.default_rng(2)
    shape = eta.shape
    h_max = rng.uniform(0.0, 1.0, shape)
    t_max = rng.choice([-1.0, 3.0], shape)
    t_arr = rng.choice([-1.0, 2.0], shape)
    vel_max = rng.uniform(0.0, 1.0, shape)
    vcell = rng.uniform(0.0, 2.0, shape)
    t, arr = 7.5, 0.3
    want_h = depth_from_eta(eta, tables)
    want_tmax = np.where(want_h > h_max, t, t_max)
    want_hmax = np.maximum(h_max, want_h)
    want_tarr = np.where((t_arr < 0.0) & (want_h > arr), t, t_arr)
    want_vel = np.maximum(vel_max, vcell)
    h = np.empty(shape)
    hbig, vbig = nit_track_cpu(eta, tables["zbed"], vcell, t, arr, h, h_max, t_max, t_arr,
                               vel_max)
    for got, want in ((h, want_h), (h_max, want_hmax), (t_max, want_tmax),
                      (t_arr, want_tarr), (vel_max, want_vel)):
        assert np.array_equal(got, want)
    assert hbig == want_h.max() and vbig == vcell.max()


def test_free_edge_skips_dry_cells_without_changing_the_result():
    """Dry edge cells are skipped by a level test; wet ones drain as before."""
    from segais.kernel import engine_nit_ref as E
    tables, eta, *_ = _random_state(seed=19, ny=4, nx=5)
    eta[:, -1] = tables["zbed"][:, -1]                # east edge dry except one cell
    eta[2, -1] += 0.8
    calls = []
    real = E.cell_volume_ij

    def counting(e, j, i, t):
        calls.append((j, i))
        return real(e, j, i, t)

    E.cell_volume_ij = counting
    try:
        out = E.free_edge_outflow(eta, {}, tables, {"E"}, 0.04, 0.5)
    finally:
        E.cell_volume_ij = real
    assert calls[0] == (2, 4) and all(c == (2, 4) for c in calls)
    assert out > 0.0
