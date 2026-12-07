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

- **Compatibility**: strict `.par` deck subset (`.asc` grids, `.bci` / `.bdy` inflows and FREE edges)
- **Primary**: TOML deck + CLI overrides (carries DEM, Manning grid, start depth, inflows and FREE edges to every solver)
- **Later**: NetCDF/Zarr run bundles

## Units

Segais computes in SI: the DEM's cell size and heights, depths and every length in a deck are
metres, flows are m3/s. It reads no coordinate system. When a `.prj` sits beside the DEM
(`dem.prj` or `dem.asc.prj`) and says the grid is in feet or in degrees, the load stops with a
message instead of running a wrong flood (a 10 ft cell read as 10 m); reproject to a metre
system first. A DEM with no `.prj` is not checked by this step.

The deck can also declare the DEM's units: `z_units` / `xy_units` in a `.par`, or
`domain.z_units` / `domain.xy_units` in a TOML deck. A unit in feet (or one Segais does not
know) stops the load. An undeclared unit loads as metres with a warning. The resolved units are
recorded in the run's `stats.json`. Both checks run on the deck's main DEM on every load,
and neither overrides the other. Other grids (`dem_fine`, roughness, start) are not checked.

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
