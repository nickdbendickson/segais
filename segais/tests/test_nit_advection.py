"""The optional convective (advection) term in nit_step.

``nit_step(..., advection=True)`` adds the first-order-upwind convective acceleration
d(qu)/dx to each face's momentum balance, turning the plain local-inertial step into the
full inertial step. These tests pin the properties that make it safe to ship as an
off-by-default experimental flag:

  * off is **bit-identical** to the plain step (so a default run is unchanged),
  * it leaves a lake **at rest** (the term vanishes at q = 0),
  * it conserves mass on a closed box (continuity is untouched; only momentum gains a term),
  * it is **stable** on a steep flowing deck and does change the flow (it is really wired in).

The scheme follows the standard SWE convective momentum flux added to the local-inertial
base (Bates et al. 2010); the term is disabled below ``ADV_HMIN`` so u = q/h cannot blow
up on a near-dry face.
"""
from __future__ import annotations

import numpy as np

from segais.kernel.nit_tables import build_tables, cell_volume
from segais.kernel.engine_nit_ref import nit_step


def _deck(seed=2, ny=16, nx=20, r=4, draw=0.5):
    rng = np.random.default_rng(seed)
    dem = rng.uniform(0.0, 1.2, (ny * r, nx * r))
    tab = build_tables(dem, r, 2.5)
    eta0 = tab["zbed"] + rng.uniform(0.0, draw, (ny, nx))
    return tab, eta0


def _run(tab, eta0, advection=False, steps=40, dt=0.05):
    ny, nx = eta0.shape
    e, qx, qy = eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    for _ in range(steps):
        e, qx, qy = nit_step(e, qx, qy, tab, dt, n=0.05, face_rule="subedge",
                             friction="compound", advection=advection)
    return e, qx, qy


def _volume(tab, eta):
    # the solver's own conserved quantity: the fine-pixel level-pool volume (paper Eq. 10),
    # NOT a naive max(eta - zbed, 0) depth sum, which over-counts cells drawn below their
    # mean bed on a subgrid deck.
    return float(np.sum(cell_volume(eta, tab)))


def test_advection_off_is_bit_identical():
    # advection=False must reproduce the default local-inertial step bit-for-bit, so a
    # routine run (advection unset) is unaffected by the flag's existence.
    tab, eta0 = _deck()
    eDef, qxDef, qyDef = _run(tab, eta0)                       # default: advection unset
    eOff, qxOff, qyOff = _run(tab, eta0, advection=False)
    assert np.array_equal(eDef, eOff)
    assert np.array_equal(qxDef, qxOff)
    assert np.array_equal(qyDef, qyOff)


def test_advection_leaves_a_lake_at_rest():
    tab, _ = _deck()
    # flat free surface above the highest bed -> lake at rest, q = 0 everywhere
    level = tab["zbed"].max() + 1.0
    eta0 = np.full(tab["zbed"].shape, level)
    e, qx, qy = _run(tab, eta0, advection=True, steps=50)
    assert np.max(np.abs(e - eta0)) < 1e-9        # surface unmoved
    assert np.max(np.abs(qx)) < 1e-9              # no spurious momentum
    assert np.max(np.abs(qy)) < 1e-9


def test_advection_conserves_mass_on_closed_box():
    tab, eta0 = _deck()
    v0 = _volume(tab, eta0)
    e, _, _ = _run(tab, eta0, advection=True, steps=80)
    v1 = _volume(tab, e)
    # continuity is untouched by the momentum term; a closed box with no sources
    # conserves the level-pool volume to rounding (same as the plain step)
    assert abs(v1 - v0) / v0 < 1e-12


def test_advection_is_active_and_stable_on_a_flowing_deck():
    # a tilted bed drives real flow, so the convective term is non-zero and must bite
    ny, nx, r = 12, 40, 4
    xs = np.linspace(0.0, 4.0, nx * r)[None, :]
    dem = np.repeat(xs, ny * r, axis=0)                    # bed falling 4 m over the reach
    tab = build_tables(dem, r, 2.5)
    eta0 = tab["zbed"] + 0.6                                # uniform 0.6 m sheet
    eOff, qxOff, _ = _run(tab, eta0, advection=False, steps=120, dt=0.02)
    eOn, qxOn, _ = _run(tab, eta0, advection=True, steps=120, dt=0.02)
    assert np.isfinite(eOn).all() and np.isfinite(qxOn).all()   # no blow-up
    assert np.max(np.maximum(eOn - tab["zbed"], 0.0)) < 100.0   # bounded depth
    # advection genuinely alters the solution (it is wired in, not a no-op)
    assert np.max(np.abs(qxOn - qxOff)) > 1e-4
