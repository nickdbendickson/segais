# Segais

Experimental flood solvers. The local-inertial core (`segais/core/`) is written from the
published methods (Bates et al. 2010, de Almeida et al. 2012, Sridharan et al. 2020); see
`segais/core/README.md` for the method, its limits (Cozzolino et al. 2019) and the
applicability check every run reports.

- **HYB**: local inertial plus a Froude-switched convective term. Default.
- **ACC**: local inertial with theta weighting.
- **COA**: ACC with the adaptive weighting factor.
- **COC**: ACC with a depth-damped convective term. **COH**: COA and COC together.
- **NIT**: Nithila-style subgrid local-inertial reference (exact volume and face tables).

## Install

```bash
python -m pip install -e ".[test]"     # Python 3.10+, numpy; a C++ compiler for the CPU builds
python -m pytest -q
```

## Interfaces

- **Compatibility**: strict `.par` deck subset (`.asc` grids, `.bci` / `.bdy` inflows and FREE edges)
- **Primary**: TOML deck + CLI overrides (carries DEM, Manning grid, start depth, inflows and FREE edges to every solver)
- **Later**: NetCDF/Zarr run bundles

## Usage

```bash
segais run deck.par
segais run example.toml --sim-time 86400 --cfl 0.4
segais run deck.par --solver nit
segais run deck.par --solver coa          # or acc, coc, coh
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
