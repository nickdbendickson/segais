# SegaisGrid: terrain conditioning for sub-grid tables

SegaisGrid is Segais's terrain conditioner (package `segais.grid`, command `segais condition`).

The NIT solver reads two things from the fine DEM: the storage of each coarse cell,
V(eta), and a bed profile along each coarse face. Ordinary DEM conditioning (wide channel
burns, raised levee cells, a full depression fill) damages both: it adds or removes storage
that is not on the ground. This package conditions the fine DEM so that **storage stays
true and the faces carry the connectivity**. It was written from the published methods
listed at the end and shares no code with any other terrain tool.

Requires NumPy only. Lines are read from GeoJSON with the standard library; coordinates
must already be in the raster's projected CRS.

## Stages

Run them in this order (`condition_from_config` does).

| Stage | What it does | Storage change |
|---|---|---|
| `bathymetry` | Lowers the bed under surveyed open water along a river line | Adds the real channel volume lidar could not see |
| `sinks` | Fills only small depressions (default: under 0.15 m deep or under 10 m2) | Removes noise pits; ponds and basins keep theirs |
| `culverts` | One-pixel slot along a culvert or bridge line, graded between the end inverts | Cut depth x one pixel |
| `channels` | Removes short rises ("plugs") along a channel line so the invert falls downstream | Cut depth x one pixel |
| `crests` | Moves a levee or road crest onto the nearest chain of coarse faces | None: only faces change |
| `auto_crests` | Finds barriers hidden inside coarse cells and puts them on a face | None |

### Bathymetry
Lidar returns the water surface. The bed is either given (surveyed levels on the line) or
estimated for a rectangular channel:

- `bathy.bed_uniform`: depth from Manning's equation with the surveyed water-surface slope
  as the friction slope. Use it with the flow on the survey day. This is the first guess of
  Neal et al. (2026).
- `bathy.fit_bed`: the bed estimation of Neal et al. (2026). Bed levels at a few knots are
  adjusted until a steady profile, `d(eta)/dx = -Sf` with `Sf = n^2 (q/h)^2 R^(-4/3)`,
  matches one or more observed water surfaces. The misfit is their Tulip function
  (quadratic within one standard error, logarithmic beyond), with a smoothness term on the
  knots. Keep knots no closer than about half a backwater length. In the test with a
  stretch of 4 m observation errors, Tulip recovers the bed to 0.24 m and the quadratic
  misfit to 0.82 m.

The estimate depends on the discharge used; a bed fitted with one flow data set should not
be reused with another. Open water is found as flat patches of the DEM (`bathy.flat_water`)
unless a mask is given. Width is measured from that mask and smoothed.

### Sinks
`sinks.priority_flood` is the improved Priority-Flood of Barnes et al. (2014). The fill is
4-connected because the solver moves water across cell edges only: a pit that could drain
through a corner is still a pit to the solver. `filter_sinks` labels each depression,
measures its area, depth and volume, and fills only the small ones.

### Culverts and channel plugs
`carve.cut_slot` cuts along the pixel chain under the line. `carve.clear_plugs` compares
the ground along a channel line with the greatest non-increasing profile lying on or below
it (the running minimum from upstream). That profile needs the least excavation of any that
only lowers ground and never rises downstream. Rises up to `max_cut` high are cut to it;
bigger ones are left and reported, since they are more likely a real control than noise.
`carve.snap_to_low_ground` first moves a mapped line onto the surveyed channel with a
least-cost path (Dijkstra, cost = height above the corridor minimum), after
Lindsay & Dhun (2015). A slot deeper than `max_cut` is refused whole.

### Crests on faces
A coarse cell has one water level, so a crest inside a cell holds nothing back. A crest
line is converted to an unbroken chain of coarse faces along cell corners, and each face
takes the highest crest level of the stretch it replaces (from `crest_z`, the line's own z,
or the fine DEM near the line). The level is stored as a minimum spill level per face
sub-edge; `nit_tables.build_tables(..., crest_x=, crest_y=)` applies it. Sub-edges crossed
by a culvert slot stay open.

`crest.barrier_scan` needs no line. For every coarse cell it computes the level water must
reach to cross the cell west-east and north-south through the fine pixels (a minimax path,
found by relaxation over all cells at once). Where that is higher than the level at which
the cell's two opposite faces open, the tables would let water through early. The crossing
level is then put on the nearer face.

## Audit
Every stage appends a record to the log with its cut and fill volume. `Conditioned.summary()`
adds:

- `cut_volume_m3`, `fill_volume_m3` and the largest storage change of any coarse cell;
- `trapped_storage_*_m3`: volume lying below each cell's lowest face, before and after.
  Water there can never leave the cell, so the part caused by pits and plugged faces is
  lost from the flood wave;
- `faces_below_cell_bed`: must be 0.

`Conditioned.write()` saves the conditioned fine DEM, the change raster, the face crests
(`.faces.npz`) and the log.

## Use

```toml
# in a deck: run `segais condition deck.toml`, then point the deck at the outputs
[domain]
dem_fine    = "out/terrain.fine.asc"
face_crests = "out/terrain.faces.npz"

[terrain.bathymetry]
lines = "rivers.geojson"      # run downstream; properties may set discharge, width, roughness
discharge = 12.0
roughness = 0.035

[terrain.sinks]
max_depth = 0.15
max_area = 10.0

[terrain.culverts]
lines = "culverts.geojson"    # properties may set z_up, z_down
max_cut = 10.0

[terrain.channels]
lines = "streams.geojson"
snap_px = 3
max_cut = 1.0

[terrain.crests]
lines = "levees.geojson"      # properties may set crest_z

[terrain.auto_crests]
min_height = 0.15
```

`python -m segais.grid.example DIR` writes a small worked case (a road bank inside
coarse cells, a culvert the survey cannot see, a plug in the channel, survey pits) with its
lines and a deck. On it the raw DEM lets water through the road, the conditioned DEM holds
it, and the culvert line lets it through again (`tests/test_grid.py::test_example_end_to_end`).

```python
from segais.grid import Conditioner
c = Conditioner(z_fine, dx_fine=1.0, r=10, xll=xll, yll=yll)
c.filter_sinks()
c.culvert(culvert_xy)
c.crest(levee_xy)
result = c.result()
tables = result.tables()        # NIT tables with the crests on the faces
print(result.summary())
```

## Limits

- NIT's default face rule (per sub-edge) lets a slot or channel through a face carry water
  as soon as it is wet, and its compound friction conveys each sub-edge by its own depth.
  The older higher-sill rule (`--face-rule sill`) keeps a face shut until one side tops its
  highest pixel; crests work with both rules.
- NIT starts every cell with its water surface at the coarse DEM level. If the coarse DEM
  is the mean of each block, every cell starts with water in its low pixels. Use the
  lowest fine pixel of each block as the coarse DEM for a dry start (the example does).
- A crest is moved by up to half a coarse cell. The sliver between the crest and its face
  joins the cell on the wrong side. Splitting such cells (Begmohammadi et al., 2021) is the
  exact treatment and is not implemented.
- Nested depressions are judged as one: a large shallow basin with a deep pit inside is
  kept or filled whole.
- The depression fill, labelling and path searches are plain Python loops. They are fine
  to a few million pixels; larger rasters should be tiled or the loops moved to C++.
- Channels are rectangular (optionally with sloped banks). Culverts are open slots, with no
  pipe-full or inlet-control limit.

## Sources

- Barnes, Lehman & Mulla (2014). Priority-flood: an optimal depression-filling and
  watershed-labeling algorithm for digital elevation models. Computers & Geosciences 62.
- Lindsay & Dhun (2015). Modelling surface drainage patterns in altered landscapes using
  LiDAR. Int. J. Geographical Information Science 29(3).
- Neal et al. (2026). Flood inundation modeling using the Surface Water Ocean Topography
  mission. Water Resources Research 62, e2025WR041527.
- Bui & Tran (2026). arXiv:2610.20789 (four DEM repairs for a sub-grid urban model: river
  and lake beds, underpasses, an excavation pit).
- Arpaia, Orlando, Ferrarin & Bonaventura (2026). High-order adaptive discontinuous finite
  elements for the shallow water equations with sub-grid irregular bathymetry. Advances in
  Water Resources 217, 105472 (use the surveyed bed as it is, without smoothing).
- Nithila Devi & Kuiry (2024). Water Resources Research, doi:10.1029/2023WR035334.

Named above as next steps, not used in this code:

- van Ormondt et al. (2025). Geoscientific Model Development 18, 843-861.
- Begmohammadi et al. (2021), sub-grid barriers by cell and edge cloning.

## Channel sinuosity

`segais.grid.sinuosity.cell_sinuosity(z_fine, dx_fine, r)` measures, for each coarse cell,
how much the channel meanders at a scale the coarse grid cannot draw: path length along the
fine-DEM flow tree over the shortest 8-connected path between points about three coarse
cells apart, averaged over the cell's main-stem pixels. A straight channel at any angle
reads 1. The NIT run raises the cell's Manning n by this factor to the power 1.5 (see the
kernel README). The flow tree and the walk are compiled (`cpu_flow.cpp`) with a NumPy
fallback; a 1,500 x 2,750 pixel DEM takes under a second.
