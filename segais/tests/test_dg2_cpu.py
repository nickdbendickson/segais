"""The compiled DG2 kernel (segais/dg2/cpu.cpp) is bit-identical to the NumPy reference
(segais/dg2/scheme2d.py), the same bar the core solvers hold: np.array_equal, every mode,
every step. dt is the shared NumPy dt_cfl, so a whole run matches to the last bit."""
import numpy as np
import pytest

from segais.dg2 import scheme2d as S


def _have_cpu():
    try:
        from segais.dg2.cpu import load_library
        load_library()
        return True
    except Exception:
        return False


HAVE_CPU = _have_cpu()
skip = pytest.mark.skipif(not HAVE_CPU, reason="no C++ compiler for the DG2 CPU build")


def _make_state(ny, nx, dx, seed):
    """A varied wet/dry field with discharge and non-hydrostatic slopes, so the limiter,
    wet/dry front, HLL dry branches and mode re-definition all fire."""
    rng = np.random.default_rng(seed)
    xx = np.linspace(0, 1, nx)[None, :] * np.ones((ny, 1))
    yy = np.linspace(0, 1, ny)[:, None] * np.ones((1, nx))
    z = 0.8 * xx + 0.5 * yy + 0.3 * np.sin(4 * xx) + 0.4 * (xx > 0.7)
    bed = S.Bed(z, dx)
    h0 = np.maximum(0.9 - bed.z0, 0.0)
    h0 = np.maximum(h0 + 0.05 * rng.standard_normal((ny, nx)) * (h0 > 0), 0.0)
    U = S.DG2State((ny, nx))
    U.h0 = np.ascontiguousarray(h0)
    wet = h0 > S.TOL_HDRY

    def w(scale, base=None):
        v = scale * rng.standard_normal((ny, nx))
        if base is not None:
            v = base + v
        return np.ascontiguousarray(np.where(wet, v, 0.0))
    U.h1x = w(0.02, -bed.z1x); U.h1y = w(0.02, -bed.z1y)
    U.qx0 = w(0.3); U.qy0 = w(0.3)
    U.qx1x = w(0.05); U.qx1y = w(0.05); U.qy1x = w(0.05); U.qy1y = w(0.05)
    return U, bed


@skip
@pytest.mark.parametrize("shape", [(12, 18), (1, 20), (20, 1), (3, 3), (40, 10)])
@pytest.mark.parametrize("limiter", [True, False])
def test_cpu_bit_identical_stepwise(shape, limiter):
    from segais.dg2 import cpu as C
    lib = C.load_library()
    ny, nx = shape
    Un, bed = _make_state(ny, nx, 5.0, seed=ny * 100 + nx)
    Uc = Un.copy()
    for a in S.DG2State.NAMES:
        setattr(Uc, a, np.ascontiguousarray(getattr(Uc, a)))
    for _ in range(10):
        dt = S.dt_cfl(Un, 5.0)
        dt = 2.0 if dt is None else min(dt, 2.0)
        S.step_dg2(Un, bed, dt, limiter=limiter)
        C.step_dg2_cpu(Uc, bed, dt, limiter=limiter, lib=lib)
    for a in S.DG2State.NAMES:
        assert np.array_equal(getattr(Un, a), getattr(Uc, a)), a


@skip
@pytest.mark.parametrize("wet_bed", [False, True])
def test_cpu_bit_identical_full_dam_break(wet_bed):
    from segais.dg2 import cpu as C
    ny, nx, dx = 10, 40, 5.0
    z = np.zeros((ny, nx))
    h0 = np.full((ny, nx), 1.0 if wet_bed else 0.0)
    h0[:, :20] = 2.0
    Un, _, sn = S.simulate_dg2(z, h0, dx, 6.0)
    Uc, _, sc = C.simulate_dg2_cpu(z, h0, dx, 6.0)
    assert sn["steps"] == sc["steps"]
    for a in S.DG2State.NAMES:
        assert np.array_equal(getattr(Un, a), getattr(Uc, a)), a


@skip
@pytest.mark.parametrize("hybrid,base", [("fv1dg2", 0.0), ("fv1dg2", 0.5),
                                          ("accdg2", 0.0), ("accdg2", 0.5)])
def test_cpu_bit_identical_hybrid_dam_break(hybrid, base):
    """The masked hybrid kernels (dg2_step_masked) are bit-identical to the NumPy hybrids:
    same FV1 mask (computed in NumPy), same masked step, full dam break."""
    from segais.dg2 import hybrid as Hy
    from segais.dg2 import cpu as C
    ny, nx, dx = 12, 40, 5.0
    z = np.zeros((ny, nx))
    h0 = np.full((ny, nx), base)
    h0[:, :20] = 2.0
    if hybrid == "fv1dg2":
        Un, _, sn = Hy.simulate_fv1dg2(z, h0, dx, 6.0)
        Uc, _, sc = C.simulate_fv1dg2_cpu(z, h0, dx, 6.0)
    else:
        Un, _, sn = Hy.simulate_accdg2(z, h0, dx, 6.0)
        Uc, _, sc = C.simulate_accdg2_cpu(z, h0, dx, 6.0)
    assert sn["steps"] == sc["steps"]
    assert sn["mean_active_frac"] == sc["mean_active_frac"]
    for a in S.DG2State.NAMES:
        assert np.array_equal(getattr(Un, a), getattr(Uc, a)), a


@skip
def test_cpu_bit_identical_hybrid_pond():
    """Calm pond with a bump: the hybrids spend most cells in FV1, so this exercises the
    masked (FV1) path heavily -- still bit-identical."""
    from segais.dg2 import hybrid as Hy
    from segais.dg2 import cpu as C
    ny, nx, dx = 20, 30, 5.0
    z = np.zeros((ny, nx))
    h0 = np.full((ny, nx), 1.0)
    h0[9:11, 14:16] = 1.2
    for npf, cpf in ((Hy.simulate_fv1dg2, C.simulate_fv1dg2_cpu),
                     (Hy.simulate_accdg2, C.simulate_accdg2_cpu)):
        Un, _, sn = npf(z, h0, dx, 10.0)
        Uc, _, sc = cpf(z, h0, dx, 10.0)
        assert sn["steps"] == sc["steps"]
        for a in S.DG2State.NAMES:
            assert np.array_equal(getattr(Un, a), getattr(Uc, a)), a


def test_accdg2_cpu_and_numpy_share_froude_default():
    """Guard the one latent drift the parity review flagged: the cpu and NumPy accdg2
    drivers must resolve the SAME default Froude switch (fr_lo, fr_hi), or a future
    scheme2d.FR_LO would silently give them different FV1 masks."""
    from segais.dg2 import cpu as C
    from segais.dg2 import hybrid as Hy
    # fr_lo is the 5th positional arg of both (z, h0, dx, sim_time, fr_lo, fr_hi, dt_max)
    # -> defaults tuple: (fr_lo, fr_hi, dt_max)
    assert C.simulate_accdg2_cpu.__defaults__[:2] == Hy.simulate_accdg2.__defaults__[:2]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
