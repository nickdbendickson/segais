"""A small worked example: `python -m segais.grid.example DIR`.

Writes a deck whose fine DEM has the usual defects (a road bank inside coarse cells with a
culvert the survey cannot see, a plug in the channel, survey pits) together with the lines
that describe them, ready for `segais condition DIR/deck.toml`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

R = 5            # fine pixels per coarse cell side
DXF = 2.0        # fine pixel (m); coarse cell = 10 m
NYC, NXC = 6, 14


def fine_dem(seed: int = 0) -> np.ndarray:
    ny, nx = NYC * R, NXC * R
    x = (np.arange(nx) + 0.5) * DXF
    rng = np.random.default_rng(seed)
    z = np.tile(20.0 - 0.005 * x, (ny, 1)) + rng.normal(0.0, 0.01, (ny, nx))
    ch = slice(ny // 2 - 2, ny // 2)                 # channel: 2 pixels (4 m) wide, 1 m deep
    z[ch, :] -= 1.0
    z[:, 36:38] = np.maximum(z[:, 36:38], 20.0 - 0.005 * x[36:38] + 2.0)   # road bank
    z[ch, 16:18] += 0.4                              # plug in the channel
    pj, pi = rng.integers(2, ny - 2, 40), rng.integers(2, nx - 2, 40)
    z[pj, pi] -= 0.1                                 # survey pits
    return z


def _asc(path: Path, a: np.ndarray, dx: float) -> None:
    with open(path, "w") as f:
        f.write(f"ncols {a.shape[1]}\nnrows {a.shape[0]}\nxllcorner 0.0\nyllcorner 0.0\n"
                f"cellsize {dx:g}\nNODATA_value -9999\n")
        np.savetxt(f, a, fmt="%.4f")


def _lines(path: Path, feats) -> None:
    doc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": props,
         "geometry": {"type": "LineString", "coordinates": xy}} for props, xy in feats]}
    path.write_text(json.dumps(doc, indent=1))


def build(folder, culvert: bool = True, inflow: float = 0.15, sim_time: float = 600.0) -> Path:
    """Write the example into `folder` and return the deck path."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    zf = fine_dem()
    ny, nx = zf.shape
    # NIT starts each cell with its water surface at the coarse DEM level, so the coarse
    # DEM is the lowest fine pixel of each cell: a dry start
    zc = zf.reshape(NYC, R, NXC, R).min(axis=(1, 3))
    _asc(d / "fine.asc", zf, DXF)
    _asc(d / "coarse.asc", zc, DXF * R)
    ymid = (ny - (ny // 2 - 1)) * DXF                # y of the channel centre line
    xmax = nx * DXF
    _lines(d / "culverts.geojson", [({"name": "road culvert"}, [[68.0, ymid], [80.0, ymid]])])
    _lines(d / "streams.geojson", [({"name": "main channel"}, [[1.0, ymid], [66.0, ymid]])])
    _lines(d / "roads.geojson", [({"name": "road"}, [[74.0, 0.0], [74.0, ny * DXF]])])
    (d / "in.bci").write_text(f"E FREE\nP {DXF * R / 2:.1f} {ymid:.1f} QVAR inflow\n")
    (d / "in.bdy").write_text(f"inflow\ninflow\n2 seconds\n{inflow} 0\n{inflow} {sim_time * 10:g}\n")
    terrain = ["[terrain.sinks]", "", "[terrain.channels]", 'lines = "streams.geojson"',
               "max_cut = 1.0", "", "[terrain.crests]", 'lines = "roads.geojson"',
               "search_px = 1", ""]
    if culvert:
        terrain = ["[terrain.culverts]", 'lines = "culverts.geojson"', ""] + terrain
    deck = d / "deck.toml"
    deck.write_text("\n".join([
        "# Worked example for SegaisGrid. First:  segais condition deck.toml",
        "# Then set dem_fine and face_crests below to the files it wrote, and run:",
        "#   segais run deck.toml --solver nit --path",
        "[domain]", 'dem = "coarse.asc"', 'dem_fine = "fine.asc"', f"r = {R}",
        f"dx_fine = {DXF}", "roughness = 0.035",
        "# the synthetic grids above are written in metres",
        'z_units = "metres"', 'xy_units = "metres"', "",
        "[sources]", 'bci = "in.bci"', 'bdy = "in.bdy"', "",
        "[time]", f"sim_time = {sim_time}", "initial_tstep = 1.0", "cfl = 0.7", "",
        "[output]", 'dirroot = "out"', 'resroot = "example"', f"saveint = {sim_time * 2}", "",
    ] + terrain) + "\n")
    return deck


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "segaisgrid_example"))
