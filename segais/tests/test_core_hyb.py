"""segais.core HYB: the Froude-switched convective term.

HYB is ACC (local inertial) plus the upwind convective term, ramped by the face
Froude number r = clamp((Fr - FR_LOW) / (FR_HIGH - FR_LOW), 0, 1). Two properties
pin it down:

  * where every face is subcritical (Fr < FR_LOW) the ramp is 0, so HYB is ACC
    bit for bit -- this reproduces segais's field finding that HYB matched ACC on
    the calm reaches, and proves the switch is off when it should be;
  * where the flow is transcritical the term engages, so HYB departs from ACC while
    still conserving mass and staying positive.
"""
import numpy as np
import pytest

from segais.core import simulate
from segais.core.params import FR_LOW

from _core_util import BACKENDS, deck


@pytest.mark.parametrize("backend", BACKENDS)
def test_hyb_is_acc_where_subcritical(backend):
    """A gentle, shallow drain keeps every face below FR_LOW, so HYB == ACC exactly."""
    ny, nx = 6, 40
    z = np.tile(-0.0002 * 10.0 * np.arange(nx), (ny, 1))   # 0.02 % fall to the east
    h0 = np.full((ny, nx), 0.3)
    d = deck(z, h0, n=0.05, dx=10.0, sim_time=200.0, free=("E",))
    ra = simulate(d, "acc", backend)
    rh = simulate(d, "hyb", backend)
    # guard the premise: the whole run stayed subcritical
    assert rh.stats["lia_check"]["max_face_froude"] < FR_LOW
    # with the ramp pinned at 0, HYB reduces to ACC with no change in any bit
    assert np.array_equal(rh.h, ra.h)
    assert np.array_equal(rh.qx, ra.qx) and np.array_equal(rh.qy, ra.qy)


@pytest.mark.parametrize("backend", BACKENDS)
def test_hyb_engages_and_conserves_on_transcritical(backend):
    """A closed wet-bed dam break goes transcritical at the front, so HYB turns the
    convective term on (departs from ACC) while mass still closes and h stays >= 0."""
    ny, nx = 8, 60
    z = np.zeros((ny, nx))
    h0 = np.zeros((ny, nx))
    h0[:, :20] = 2.0
    d = deck(z, h0, n=0.0, dx=5.0, sim_time=60.0)
    ra = simulate(d, "acc", backend)
    rh = simulate(d, "hyb", backend)
    assert rh.stats["lia_check"]["max_face_froude"] > FR_LOW        # it did go transcritical
    assert np.max(np.abs(rh.h - ra.h)) > 1e-6                       # convection changed the answer
    v0 = rh.stats["initial_volume_m3"]
    assert abs(rh.stats["mass_error_m3"]) / v0 < 1e-9
    assert np.all(rh.h >= 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_hyb_lake_at_rest(backend):
    """HYB is well balanced: a bumpy lake does not move (the Froude ramp sees Fr = 0)."""
    rng = np.random.default_rng(7)
    ny, nx = 10, 12
    z = rng.uniform(0.0, 0.9, (ny, nx))
    z[3:5, 7:10] = 1.3
    eta0 = 1.0
    h0 = np.where(z < eta0, eta0 - z, 0.0)
    r = simulate(deck(z, h0, dx=5.0, sim_time=200.0), "hyb", backend)
    assert np.max(np.abs(r.h - h0)) < 1e-12
    assert r.track.vmax.max() < 1e-10
