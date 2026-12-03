"""Shared helpers for the segais.core tests."""
import numpy as np
import pytest

from segais.deck import Deck, Series


def have_cpu():
    try:
        from segais.core.cpu import load_library
        load_library()
        return True
    except Exception:
        return False


BACKENDS = ["numpy", pytest.param("cpu", marks=pytest.mark.skipif(
    not have_cpu(), reason="no C++ compiler for the core CPU build"))]


def deck(z, h0=None, n=0.03, dx=10.0, sim_time=60.0, dt_max=5.0, cfl=0.7, free=(),
         sources=(), valid=None):
    z = np.asarray(z, dtype=np.float64)
    nn = np.full(z.shape, n) if np.isscalar(n) else np.asarray(n, float)
    return Deck(z=z, n=nn, dx=dx, sim_time=sim_time, initial_tstep=dt_max, cfl=cfl,
                h0=None if h0 is None else np.asarray(h0, float), free=set(free),
                sources=list(sources), valid=valid)


def const_series(q, t_end=1e9):
    return Series(np.array([0.0, t_end]), np.array([q, q]))


def bits(a):
    return np.ascontiguousarray(a).view(np.uint64)
