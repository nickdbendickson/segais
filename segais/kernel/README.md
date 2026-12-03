# segais/kernel

The NIT subgrid reference solver and the shared build helper. The local-inertial solvers
(ACC, COA, COC, COH, HYB) live in `segais/core/`.

| File | What it is |
|---|---|
| `nit_tables.py` | Exact Nithila-style volume and common-edge face-area tables (paper Eqs. 10–11). |
| `engine_nit_ref.py` | NumPy reference local-inertial step on the Nithila tables, plus no-data walls, FREE edges and the positivity limiter. |
| `nit_connectivity.py` | Face filter (higher sill) and the optional 4-connected path-traced face area. |
| `cpu_kernels_nit.cpp`, `nit_backend.py` | OpenMP C++ build of the higher-sill NIT step, bit-identical to the NumPy step. |
| `cpu_backend.py` | `compile_cached`: compiles a C++ kernel once per source, compiler and flags into `~/.cache/segais`, and finds OpenMP (Homebrew libomp on a Mac). |
| `NIT_BASELINE.md` | The frozen NIT reference formulation. |

`segais run deck --solver nit` (`--backend auto|cpu|numpy`, `--path` for path-traced faces on NumPy).
Writes `run.max`, `run.maxVc` and `run.stats.json`. `r=1` is plain local-inertial on the DEM; a
TOML deck can give `domain.dem_fine` and `domain.r` for the subgrid.

Remaining optional steps: polynomial fits (paper form), a Metal build, and a full connected-component
check inside each coarse cell.
