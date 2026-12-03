"""End-to-end NIT fine-DEM smoke: subgrid volume < flat-cell volume."""
from pathlib import Path

from segais.cli import _run_nit_ref
from segais.loaders.toml import load_toml


def test_nit_fine_dem_volume_smaller():
    """A channel in the fine DEM must store less volume than a flat cell at the same eta."""
    here = Path(__file__).parent.parent / "examples"
    deck = load_toml(here / "nit_fine_dem.toml")
    assert deck.r == 2
    assert deck.z_fine is not None

    # Flat reference (r=1 on the coarse grid)
    flat = deck
    flat.z_fine = None
    flat.r = 1
    stats_flat = _run_nit_ref(flat)
    # Real subgrid
    deck = load_toml(here / "nit_fine_dem.toml")
    stats_sub = _run_nit_ref(deck)

    # Subgrid channel holds less water than a flat cell at the same free surface.
    assert stats_sub["final_volume"] < stats_flat["final_volume"]
