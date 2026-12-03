# NIT baseline (frozen)

Decision recorded 2026-12-03. Confirmed after FV1 reference and small-DEM checks.

## Kept as the reference formulation

- Exact sorted volume tables (Nithila Eq. 10).
- Higher-sill common-edge face area (default).
- 24-iteration bisection inversion.
- Path-tracing (4-connected flood-fill) remains optional via `path=True`; not the default.

## Explicitly deferred

- Polynomial fits.
- Compiled NIT kernels.
- Safeguarded Newton / secant inversion (only if profiling shows a bottleneck).
- Union-find, Kruskal, Dijkstra, A* connectivity.

## Rationale

Matches ACC on flat beds, conserves mass to ~1e-7, and is fully auditable.
Differences appear only when the fine DEM contains subgrid topography.
A minimal FV1 (HLLC) reference exists for flat-bed side-by-side checks; it does not change the NIT baseline.
