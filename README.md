# Segais

Experimental flood solvers, independent of Boann:

- **HYB**: Froude-switched hybrid (local-inertial base + convective term). Default.
- **NIT**: Nithila-style subgrid local-inertial reference (exact volume and face tables).
- **COA / COC / COH**: the CO solvers from Boann 8.3.8 (`segais/co/`), with `acc` as their reference.

## Install

```bash
python -m pip install -e ".[test]"     # Python 3.10+, numpy; a C++ compiler for the CPU builds
python -m pytest -q
```

## Interfaces

- **Compatibility**: strict LISFLOOD-FP `.par` subset
- **Primary**: TOML deck + CLI overrides (carries DEM, Manning grid, start depth, inflows and FREE edges to every solver)
- **Later**: NetCDF/Zarr run bundles

## Usage

```bash
segais run deck.par
segais run example.toml --sim-time 86400 --cfl 0.4
segais run deck.par --solver nit
segais run deck.par --solver coa          # or coc, coh, acc
```

`--backend auto` (default) uses the compiled CPU build and falls back to NumPy where there is one.
Compiled libraries are cached in `~/.cache/segais` (HYB, NIT) and `~/.cache/DamSafety/metalflood` (CO).
