# Segais

Experimental flood solvers. The local-inertial core (`segais/core/`) is written from the
published methods (Bates et al. 2010, de Almeida et al. 2012, Sridharan et al. 2020); see
`segais/core/README.md` for the method, its limits (Cozzolino et al. 2019) and the
applicability check every run reports.

- **ACC**: local inertial with theta weighting. Default.
- **NIT**: Nithila-style subgrid local inertial (exact volume and face tables, hidden-barrier
  scan, channel sinuosity). The most accurate at a given coarse cell size on real terrain.
- **COC**: ACC with a depth-damped convective term. Use for a dam break on a flat wet bed.
- **COA**, **COH** (experimental): ACC and COC with the adaptive weighting factor. On the
  Absaraka and Soukup dam breaks they scored no better than ACC and spread 4-9 % more.

HYB (Froude-switched convection) was removed on 2026-12-04: it matched ACC within 0.002 CSI
on every field test.

## Install

```bash
python -m pip install -e ".[test]"     # Python 3.10+, numpy; a C++ compiler for the CPU builds
python -m pytest -q
```

## Interfaces

Deck files are checked on load: an ASCII grid whose header disagrees with its data, a `.bdy`
series with no points, too few points or times that go backwards, and a `dirroot` / `resroot`
that leaves the deck's folder are refused. `segais run --out-dir DIR` writes elsewhere.

- **Compatibility**: strict `.par` deck subset (`.asc` grids, `.bci` / `.bdy` inflows and FREE edges)
- **Primary**: TOML deck + CLI overrides (carries DEM, Manning grid, start depth, inflows and FREE edges to every solver)
- **Later**: NetCDF/Zarr run bundles

## Units

Segais computes in SI: the DEM's cell size and heights, depths and every length in a deck are
metres. A point source (a `.bdy` value) is a flow per unit width, in m2/s: a source cell
receives `q * dt * cell_size` m3 per step, so a hydrograph in m3/s must be divided by the cell
size first. Before its first time a series holds its first value, and after its last time its
last value. Segais does not reproject or convert units. Two checks stop a grid in the
wrong units instead of running a wrong flood (a 10 ft cell read as 10 m):

- **The `.prj` beside each grid** (`dem.prj` or `dem.asc.prj`, in WKT1, ESRI, WKT2 or the old
  ArcInfo form; the DEM, `dem_fine`, the roughness grid and the start grid). Degrees, a
  horizontal unit other than the metre (in a map projection or a local site system), or a
  Mercator or Plate Carree projection (a Web Mercator grid metre, EPSG:3857, is about 0.67 m on
  the ground in North Dakota) stop the load. For the grids of
  heights or depths (DEM, `dem_fine`, start) a height unit other than the metre stops it too.
  A grid with no `.prj` is not checked by this step, and a `.prj` with no vertical CRS says
  nothing about the heights.
- **The deck's declaration**: `z_units` / `xy_units` in a `.par`, or in the `[domain]` table
  of a TOML deck. A unit in feet (or one Segais does not know) stops the load. An undeclared
  unit loads as metres with a warning. The resolved units are recorded in the run's
  `stats.json`.

Both checks run on every load, and neither overrides the other.

Converting a grid in feet with GDAL (3.4 or later):

- **Name the `.prj`**: `gdalwarp -s_srs dem.prj -t_srs ...`. GDAL's ASCII-grid driver reads only
  `dem.prj` (not `dem.asc.prj`) in WKT1 or ESRI form, and with no source CRS `gdalwarp`
  relabels the grid instead of reprojecting it. An old ArcInfo `.prj` (`Projection ...`
  lines) cannot be passed this way: name it `dem.prj` and leave out `-s_srs`. GDAL reads only
  `FEET`, `METERS` or a number as its `Units` (`FT` and `FOOT` come back as metres), so change
  those to `FEET` first.
- **Save the `.prj` without a byte-order mark** (as ASCII, or UTF-8 without a BOM). GDAL refuses
  such a file with `-s_srs` and ignores it beside the grid.
- **Keep the values as floating point**: add `-ot Float32` to `gdalwarp`, and use a floating
  type in any tool that multiplies them (`gdal_calc.py --type=Float32`), or a grid of whole
  numbers keeps whole numbers after conversion.
- **The `.prj` records a vertical CRS in feet on NAVD88 or NGVD29**: target the same vertical
  datum in metres (in UTM zone 14N, `-t_srs EPSG:26914+5703` for NAVD88, `EPSG:26914+7968` for
  NGVD29). `gdalwarp` converts the heights as it reprojects: do not multiply them again. A
  target on another datum would also shift them (NGVD29 to NAVD88 adds the datum offset, to
  the depths of a start grid as well).
- **The `.prj` records a vertical CRS in metres**: keep NAVD88 or NGVD29 in the target too.
  With a 2-D target GDAL may turn the heights into ellipsoidal heights.
- **Any other vertical CRS** (another datum, an ellipsoidal one, or one defined through a geoid
  model): add `-novshift`, then multiply heights in feet by 0.3048 (US survey feet: 0.3048006).
- **The `.prj` records no vertical CRS**, or only an ArcInfo `Zunits` (GDAL does not read it):
  the heights are left as they are. Multiply heights in feet by 0.3048 (US survey feet:
  0.3048006), then declare `z_units` as metres: when the `.prj` does not say the heights are in
  feet, the declaration is the only guard.
- **A roughness grid** whose `.prj` records a vertical CRS: add `-novshift`, or GDAL treats the
  roughness values as heights and converts them.
- **A local (site) system** (`LOCAL_CS`, `ENGCRS`) cannot be reprojected: no transformation
  links it to a map projection. Multiply `xllcorner`, `yllcorner` and `cellsize` in the grid's
  header by the metres per unit, and the heights too if they are in feet, then give the grid a
  `.prj` with the site system in metres, or none.

## Usage

```bash
segais run deck.par
segais run example.toml --sim-time 86400 --cfl 0.4
segais run deck.par --solver nit
segais run deck.par --solver coc          # or acc, coa, coh
segais run deck.par --solver acc --theta 1.0
segais condition deck.toml                # condition the fine DEM as the deck's [terrain] table says
```

`segais condition` prepares a fine DEM for the subgrid tables (small-sink filter, culvert slots,
channel plugs, levee and road crests on cell faces, river beds under open water) and reports what
it changed. See `segais/grid/README.md` (SegaisGrid).

`--backend auto` (default) uses the compiled CPU build and falls back to NumPy where there is one.
Compiled libraries are cached in `~/.cache/segais`. `SEGAIS_THREADS=N` sets the thread count
(`OMP_NUM_THREADS` is honoured too). With neither set, the core solvers use the cores the
process may run on, at most one thread per 16,384 cells, and idle threads sleep so several
runs can share a machine (`SEGAIS_OMP_SPIN=1` keeps them spinning).
There is no GPU backend yet.
