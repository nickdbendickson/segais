# NIT baseline (frozen)

Decision recorded 2026-12-03. Higher-sill is the paper default and stays the production face rule.

## Kept as the reference formulation

- Exact sorted volume tables (Nithila Eq. 10).
- Higher-sill common-edge face area (default; paper construction).
- 24-iteration bisection inversion.
- Path-tracing (4-connected flood-fill) remains optional via `path=True` / `--path`; not the default.

## Real-DEM check (USGS 3DEP 1 m clip, Absaraka ND area)

64x64 fine, r=4 -> 16x16 coarse, 20 steps, n=0.05:

- NIT (higher-sill): 768 m3, 237 wet cells
- NIT (path-tracing): 794 m3, 253 wet cells
- HYB (mean bed, same coarse grid): 614 m3, 179 wet cells

NIT stores ~154 m3 more than mean-bed HYB. Path-tracing adds ~26 m3 and 16 wet cells versus higher-sill.

## Deferred

- Polynomial fits.
- Safeguarded Newton / secant inversion (only if profiling shows a bottleneck).
- Union-find, Kruskal, Dijkstra, A* connectivity.
- AMR.

## Rationale

Matches ACC on flat beds, conserves mass to ~1e-7, and is fully auditable.
Differences appear only when the fine DEM contains subgrid topography.
Higher-sill is the Nithila paper default; path-tracing is the stricter audit switch.
