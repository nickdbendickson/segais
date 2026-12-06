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


def _block_mean_deck(tmp_path, extra=""):
    """A 2 x 3 coarse deck (r = 4) whose coarse DEM is the block mean of a rough fine DEM,
    so the coarse level sits above each cell's lowest sub-cell. No sources."""
    from segais.asc import write_asc
    rng = np.random.default_rng(4)
    r, ny, nx = 4, 2, 3
    fine = rng.uniform(0.0, 1.0, (ny * r, nx * r))
    coarse = fine.reshape(ny, r, nx, r).mean(axis=(1, 3))
    write_asc(str(tmp_path / "fine.asc"), fine, 0.0, 0.0, 1.0)
    write_asc(str(tmp_path / "coarse.asc"), coarse, 0.0, 0.0, 4.0)
    (tmp_path / "deck.toml").write_text(
        '[domain]\ndem = "coarse.asc"\ndem_fine = "fine.asc"\nr = 4\nroughness = 0.04\n'
        + extra + '[time]\nsim_time = 10.0\ninitial_tstep = 1.0\n')
    return load_toml(tmp_path / "deck.toml"), coarse


def test_dry_start_from_the_lowest_subcell(tmp_path):
    """No start depth: every cell starts dry at its lowest sub-cell, so nothing moves. A
    start depth is still measured from the coarse DEM."""
    deck, coarse = _block_mean_deck(tmp_path)
    stats = _run_nit_ref(deck)
    assert stats["final_volume"] == 0.0 and stats["max_depth_m"] == 0.0
    deck.h0 = np.full(coarse.shape, 0.2)
    stats = _run_nit_ref(deck)
    from segais.kernel.nit_tables import build_tables, cell_volume
    t = build_tables(deck.z_fine, r=4, dx_fine=1.0)      # volume tables ignore crests
    want = float(cell_volume(deck.z + 0.2, t).sum())       # no sources, no edges: kept
    assert abs(stats["final_volume"] - want) < 1e-9


def test_auto_crests_deck_keys(tmp_path):
    """The scan is on by default and is reported; the deck can turn it off or set the
    height."""
    deck, _ = _block_mean_deck(tmp_path)
    assert deck.auto_crests and deck.crest_min_height == 0.15
    assert isinstance(_run_nit_ref(deck)["auto_crests"], dict)
    deck, _ = _block_mean_deck(tmp_path, "auto_crests = false\ncrest_min_height = 0.5\n")
    assert not deck.auto_crests and deck.crest_min_height == 0.5
    assert _run_nit_ref(deck)["auto_crests"] == "off"


def test_cli_smoke_deck_gets_wet(tmp_path):
    """The example deck run through the CLI moves water (it used to have no start water, so a
    CLI run stayed dry and proved nothing)."""
    import json
    import shutil

    from segais.cli import main

    here = Path(__file__).parent.parent / "examples"
    for solver in ("acc", "nit"):
        case = tmp_path / solver
        case.mkdir()
        for f in here.iterdir():
            shutil.copy(f, case / f.name)
        assert main(["run", str(case / "nit_fine_dem.toml"), "--solver", solver,
                     "--backend", "cpu"]) == 0
        out = case / "results"
        stats = json.loads(next(out.glob("*.stats.json")).read_text())
        assert stats["max_velocity_mps"] > 0.1, (solver, stats["max_velocity_mps"])
        assert abs(stats["mass_error_m3"]) < 1e-9, (solver, stats["mass_error_m3"])
        mx = np.loadtxt(next(out.glob("*.max")), skiprows=6)
        assert (mx > 0.01).sum() > 4, (solver, mx)      # spread past the 4 start cells
