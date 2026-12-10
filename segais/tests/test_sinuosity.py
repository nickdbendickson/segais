"""Channel sinuosity per coarse cell (segais.grid.sinuosity) and its use in NIT runs."""
import numpy as np
import pytest

from segais.grid.sinuosity import cell_sinuosity, flow_tree, flow_tree_py
from segais.kernel.cpu_backend import find_compiler

HAVE_CXX = find_compiler() is not None


def _valley(meander: bool, nx=600, ny=100, dx=2.0):
    """A valley sloping east with a 2 m deep channel, straight or a sine of 50 m
    amplitude and 300 m wavelength (sinuosity 1.23)."""
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    yc = ny * dx / 2 + (50.0 * np.sin(2 * np.pi * x / 300.0) if meander else 0.0 * x)
    slope = (50.0 * 2 * np.pi / 300.0 * np.cos(2 * np.pi * x / 300.0)) if meander else 0.0 * x
    dist = np.abs(y[:, None] - yc[None, :]) / np.sqrt(1 + slope[None, :] ** 2)
    z = 10.0 - 1e-3 * x[None, :] + 0.002 * np.abs(y[:, None] - ny * dx / 2)
    return z - np.where(dist <= 8.0, 2.0, 0.0), dx


def test_straight_channel_has_no_sinuosity():
    z, dx = _valley(False)
    res = cell_sinuosity(z, dx, 25, channel_area=1000.0)
    assert res["channel_cells"] > 0
    assert np.allclose(res["sinuosity"], 1.0)


def test_meander_is_seen_only_where_the_cells_cannot_draw_it():
    z, dx = _valley(True)
    coarse = cell_sinuosity(z, dx, 25, channel_area=1000.0)       # 50 m cells
    fine = cell_sinuosity(z, dx, 2, channel_area=1000.0)          # 4 m cells
    assert 1.08 < coarse["mean_in_channel_cells"] < 1.3
    assert fine["mean_in_channel_cells"] < 1.03
    assert (coarse["sinuosity"] >= 1.0).all()


@pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")
def test_compiled_flow_tree_matches_python():
    rng = np.random.default_rng(0)
    z = np.round(rng.uniform(0.0, 1.0, (40, 50)), 2)    # many ties
    z[10:20, :] = 0.2                                    # a flat
    a, b = flow_tree(z, "cpu"), flow_tree_py(z)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    s1 = cell_sinuosity(z, 1.0, 5, channel_area=20.0, backend="cpu")["sinuosity"]
    s2 = cell_sinuosity(z, 1.0, 5, channel_area=20.0, backend="python")["sinuosity"]
    assert np.allclose(s1, s2, rtol=1e-14, atol=0)


def test_run_reports_and_can_turn_off(tmp_path):
    from segais.cli import _run_nit_ref
    from segais.tests.test_nit_fine_dem import _block_mean_deck
    deck, _ = _block_mean_deck(tmp_path)
    assert deck.sinuosity and deck.sinuosity_exponent == 1.5
    assert isinstance(_run_nit_ref(deck)["sinuosity"], dict)
    deck, _ = _block_mean_deck(tmp_path, "sinuosity = false\n")
    assert _run_nit_ref(deck)["sinuosity"] == "off"
