"""End-to-end NIT fine-DEM smoke: subgrid channel holds more volume than a flat cell."""
from pathlib import Path

import numpy as np

from segais.cli import _run_nit_ref
from segais.loaders.toml import load_toml


def test_nit_fine_dem_volume_larger():
    """A channel (lower bed) in the fine DEM stores more water than a flat cell at the same eta."""
    here = Path(__file__).parent.parent / "examples"
    deck = load_toml(here / "nit_fine_dem.toml")
    assert deck.r == 2
    assert deck.z_fine is not None

    # Put a uniform free surface above the bed so volume is non-zero.
    eta0 = 10.5
    deck.h0 = np.maximum(eta0 - deck.z, 0.0)

    # Flat reference (r=1 on the coarse grid)
    flat = load_toml(here / "nit_fine_dem.toml")
    flat.z_fine = None
    flat.r = 1
    flat.h0 = np.maximum(eta0 - flat.z, 0.0)
    stats_flat = _run_nit_ref(flat)

    # Real subgrid
    stats_sub = _run_nit_ref(deck)

    # Lower channel holds more water than a flat cell at the same free surface.
    assert stats_sub["final_volume"] > stats_flat["final_volume"]
