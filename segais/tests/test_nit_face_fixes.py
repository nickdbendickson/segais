"""The experimental NIT face fixes (2026-12-05), all off by default.

thin_cap   - cap sub-edge depths on downhill faces at the upstream cell's mean wet depth
fric_seed  - start a newly wet face's friction from the steady Manning flux
slope_gate - scale the "slope" drop by bed slope (gentle faces fall back to "subedge")
theta_min  - adaptive upwind theta blend of the old discharge (Sridharan 2020)

These pin: the compiled kernel matches the numpy reference for each fix; each fix changes
the result (else it is dead code); off is bit-identical to the plain step; and the unit
behaviour of each helper.
"""
from __future__ import annotations

import numpy as np
import pytest

from segais.kernel.engine_nit_ref import (G, _face_q_from_sums, gate_weight, nit_step,
                                          thin_cap_depths, wet_depth)
from segais.kernel.nit_backend import nit_step_cpu
from segais.kernel.nit_tables import build_tables

FIXES = [
    {"thin_cap": 0.3},
    {"thin_cap": 100.0},
    {"fric_seed": True},
    {"slope_gate": (0.005, 0.02)},
    {"slope_gate": (0.01, 0.01)},
    {"theta_min": 0.7},
    {"thin_cap": 100.0, "thin_slope": 0.02},
    {"thin_cap": 0.3, "fric_seed": True, "slope_gate": (0.005, 0.02), "theta_min": 0.7},
]


def _deck(seed=3, ny=12, nx=16, r=4, tilt=0.05):
    """A random wet bed tilted down towards -x, so faces have a bed fall."""
    rng = np.random.default_rng(seed)
    dem = rng.uniform(0.0, 1.2, (ny * r, nx * r))
    dem += tilt * np.arange(nx * r)[None, :] * 2.5 / r
    tables = build_tables(dem, r, 2.5)
    eta0 = tables["zbed"] + rng.uniform(0.0, 0.5, (ny, nx))
    return tables, eta0


def _state(eta0):
    ny, nx = eta0.shape
    return eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))


@pytest.mark.parametrize("kw", FIXES)
@pytest.mark.parametrize("friction", ["compound", "mean"])
def test_fix_cpu_matches_reference(kw, friction):
    """Compiled vs numpy, slope rule with advection on, 20 steps."""
    tables, eta0 = _deck()
    a, b = _state(eta0), _state(eta0)
    for _ in range(20):
        a = nit_step(*a, tables, 0.05, n=0.05, friction=friction, advection=True, **kw)
        b = nit_step_cpu(*b, tables, 0.05, n=0.05, friction=friction, advection=True, **kw)
    for x, y in zip(a, b):
        assert np.max(np.abs(x - y)) < 1e-12


@pytest.mark.parametrize("kw", [{"thin_cap": 0.3}, {"fric_seed": True}, {"theta_min": 0.7}])
def test_fix_cpu_matches_reference_subedge(kw):
    """The same on the "subedge" rule (thin_cap, fric_seed and theta are rule-agnostic)."""
    tables, eta0 = _deck(seed=4)
    a, b = _state(eta0), _state(eta0)
    for _ in range(20):
        a = nit_step(*a, tables, 0.05, n=0.05, face_rule="subedge", **kw)
        b = nit_step_cpu(*b, tables, 0.05, n=0.05, face_rule="subedge", **kw)
    for x, y in zip(a, b):
        assert np.max(np.abs(x - y)) < 1e-12


@pytest.mark.parametrize("kw", FIXES[:-1])
def test_fix_changes_result(kw):
    tables, eta0 = _deck(seed=5)
    a, b = _state(eta0), _state(eta0)
    for _ in range(40):
        a = nit_step_cpu(*a, tables, 0.05, n=0.05)
        b = nit_step_cpu(*b, tables, 0.05, n=0.05, **kw)
    assert np.max(np.abs(a[0] - b[0])) > 1e-6


def test_off_is_bit_identical():
    """Explicit off values give the same bits as the defaults, on both paths."""
    tables, eta0 = _deck(seed=6)
    off = {"thin_cap": 0.0, "fric_seed": False, "slope_gate": None, "theta_min": 0.0,
           "thin_slope": 0.0}
    a, b = _state(eta0), _state(eta0)
    c, d = _state(eta0), _state(eta0)
    for _ in range(10):
        a = nit_step_cpu(*a, tables, 0.05, n=0.05)
        b = nit_step_cpu(*b, tables, 0.05, n=0.05, **off)
        c = nit_step(*c, tables, 0.05, n=0.05)
        d = nit_step(*d, tables, 0.05, n=0.05, **off)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    for x, y in zip(c, d):
        assert np.array_equal(x, y)


def test_gate_full_is_slope_and_zero_is_subedge():
    """A gate that is always 1 is the plain slope rule; always 0 is the subedge rule."""
    tables, eta0 = _deck(seed=7)
    runs = {}
    for name, kw in {"slope": {}, "gate1": {"slope_gate": (-1.0, -1.0)},
                     "subedge": {"face_rule": "subedge"},
                     "gate0": {"slope_gate": (1e9, 1e9)}}.items():
        s = _state(eta0)
        for _ in range(15):
            s = nit_step_cpu(*s, tables, 0.05, n=0.05, **kw)
        runs[name] = s
    for x, y in zip(runs["slope"], runs["gate1"]):
        assert np.array_equal(x, y)
    for x, y in zip(runs["subedge"], runs["gate0"]):
        assert np.array_equal(x, y)


def test_gate_weight():
    assert gate_weight(0.001, 0.005, 0.02) == 0.0
    assert gate_weight(0.03, 0.005, 0.02) == 1.0
    assert gate_weight(0.0125, 0.005, 0.02) == pytest.approx(0.5)
    assert gate_weight(0.01, 0.01, 0.01) == 1.0
    assert gate_weight(0.0099, 0.01, 0.01) == 0.0


def test_thin_cap_depths():
    d = np.array([0.1, 0.4, 0.8])
    # left upstream (higher surface), bed falls left->right, thin cell: capped
    assert np.allclose(thin_cap_depths(d, 2.0, 1.0, 5.0, 4.0, 0.3, 9.0, 0.5), [0.1, 0.3, 0.3])
    # bed rises downstream: untouched
    assert thin_cap_depths(d, 2.0, 1.0, 4.0, 5.0, 0.3, 9.0, 0.5) is d
    # upstream cell deeper than the threshold: untouched
    assert thin_cap_depths(d, 2.0, 1.0, 5.0, 4.0, 0.6, 9.0, 0.5) is d
    # right upstream: uses the right cell's wet depth
    assert np.allclose(thin_cap_depths(d, 1.0, 2.0, 4.0, 5.0, 9.0, 0.2, 0.5), [0.1, 0.2, 0.2])
    # min_fall: a 1 m bed fall is capped at min_fall 1.0, left alone at 1.5
    assert np.allclose(thin_cap_depths(d, 2.0, 1.0, 5.0, 4.0, 0.3, 9.0, 0.5, 1.0),
                       [0.1, 0.3, 0.3])
    assert thin_cap_depths(d, 2.0, 1.0, 5.0, 4.0, 0.3, 9.0, 0.5, 1.5) is d


def test_wet_depth():
    tables, eta0 = _deck(seed=8)
    hw = wet_depth(eta0, tables)
    s = tables["s"]
    j, i = 3, 5
    d = eta0[j, i] - s[j, i]
    assert hw[j, i] == pytest.approx(d[d > 0].mean())
    assert np.all(wet_depth(tables["zbed"], tables) == 0.0)


def test_fric_seed_first_step():
    """A newly wet face (q = 0) gets friction from the steady Manning flux: with the
    seed, one step from rest lands below the frictionless value, and a steady face
    (q already at K sqrt(S) / n) is untouched by the seed."""
    nedge, dx, dx_fine, dt, n = 4, 10.0, 2.5, 1.0, 0.05
    sd, sd53 = 0.5 * nedge, 0.5 ** (5.0 / 3.0) * nedge
    slope = -0.01
    q0 = _face_q_from_sums(sd, sd53, nedge, 0.0, slope, n, dt, dx, dx_fine)
    q1 = _face_q_from_sums(sd, sd53, nedge, 0.0, slope, n, dt, dx, dx_fine, fric_seed=True)
    h = sd * dx_fine / dx
    assert q0 == pytest.approx(-dt * G * h * slope)        # frictionless first step
    assert 0.0 < q1 < q0
    k = sd53 * dx_fine / dx
    qn = k * np.sqrt(abs(slope)) / n
    assert q1 == pytest.approx(-dt * G * h * slope / (1.0 + G * dt * n * n * qn * h / k ** 2))
    a = _face_q_from_sums(sd, sd53, nedge, qn, slope, n, dt, dx, dx_fine)
    b = _face_q_from_sums(sd, sd53, nedge, qn, slope, n, dt, dx, dx_fine, fric_seed=True)
    assert a == b


def test_theta_blend():
    """theta = 1 - dt/dx min(|q|/h, sqrt(g h)), clipped at theta_min, blends towards the
    upstream face; q_nb = q leaves the step unchanged."""
    nedge, dx, dx_fine, dt, n = 4, 10.0, 2.5, 2.0, 0.05
    sd, sd53 = 1.0 * nedge, 1.0 * nedge
    q, slope = 2.0, -0.001
    base = _face_q_from_sums(sd, sd53, nedge, q, slope, n, dt, dx, dx_fine)
    same = _face_q_from_sums(sd, sd53, nedge, q, slope, n, dt, dx, dx_fine,
                             theta_min=0.7, q_nb=q)
    assert same == pytest.approx(base)
    lo = _face_q_from_sums(sd, sd53, nedge, q, slope, n, dt, dx, dx_fine,
                           theta_min=0.7, q_nb=0.0)
    th = 1.0 - dt / dx * min(q / 1.0, np.sqrt(G * 1.0))
    assert th < 1.0
    th = max(th, 0.7)
    fric = G * dt * n * n * q * 1.0 / 1.0
    assert lo == pytest.approx((th * q - dt * G * 1.0 * slope) / (1.0 + fric))
    assert lo < base


def _toml_deck(td, domain_extra=""):
    from segais.loaders.toml import load_toml
    ny, nx = 2, 2
    (td / "dem.asc").write_text(
        f"ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize 30\nNODATA_value -9999\n"
        "100 100.5\n99.5 100\n")
    (td / "run.toml").write_text(
        '[domain]\ndem = "dem.asc"\nroughness = 0.05\n' + domain_extra +
        "\n[time]\nsim_time = 60.0\n")
    return load_toml(td / "run.toml")


def test_default_is_theta_and_gate(tmp_path):
    """Since 2026-12-05 NIT decks default to theta 0.7 + slope gate (0.002, 0.005); the
    other two fixes stay off. Both loaders and the bare Deck agree."""
    from segais.deck import Deck
    from segais.loaders.par import load_par
    d = Deck(z=np.zeros((2, 2)), n=np.full((2, 2), 0.05), dx=30.0)
    assert d.theta_min == 0.7 and d.slope_gate == (0.002, 0.005)
    assert d.thin_cap == 0.0 and d.fric_seed is False
    t = _toml_deck(tmp_path)
    assert t.theta_min == 0.7 and t.slope_gate == (0.002, 0.005)
    (tmp_path / "run.par").write_text("demfile dem.asc\nfpfric 0.05\nsim_time 60\n")
    p = load_par(tmp_path / "run.par")
    assert p.theta_min == 0.7 and p.slope_gate == (0.002, 0.005)


def test_toml_can_turn_defaults_off(tmp_path):
    t = _toml_deck(tmp_path, "theta_min = 0.0\nslope_gate = false\n")
    assert t.theta_min == 0.0 and t.slope_gate is None
    t = _toml_deck(tmp_path, "slope_gate = [0.001, 0.01]\n")
    assert t.slope_gate == (0.001, 0.01)
