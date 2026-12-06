# NIT baseline (frozen)

> **Current defaults (2026-12-05):** face rule `slope` (since 2026-12-04), compound friction,
> theta blend `theta_min 0.7` and bed-slope gate `(0.002, 0.005)` (segais #25), hidden-barrier
> scan and channel sinuosity on with a fine DEM. See `README.md` in this folder. This file keeps
> the 2026-12-03 baseline as it was decided; its numbers predate all of those changes.

> **Superseded 2026-12-03 (later the same day).** The default face rule is now the
> per-sub-edge rule and the default friction is compound (summed sub-edge conveyance).
> The paper's Eq. 11 sums the wetted area per sub-segment, which is the per-sub-edge rule;
> "higher-sill" was a stricter reading. Higher-sill stays available as `--face-rule sill`
> and mean-depth friction as `--nit-friction mean`. The sections below record the earlier
> decision and its numbers, which were made with higher-sill and mean-depth friction (and
> before the volume-table block-gather fix).

Decision recorded 2026-12-03. Higher-sill was the paper default and the production face rule.

## Kept as the reference formulation

- Exact sorted volume tables (Nithila Eq. 10).
- Higher-sill common-edge face area (default until superseded; now `--face-rule sill`).
- 24-iteration bisection inversion (replaced 2026-12-03 by the exact closed-form inverse of the sorted table; the bisection's leftover error was carried forward as a mass error, about 1e-3 of the inflow on EA5).
- Path-tracing (4-connected flood-fill) remains optional via `path=True` / `--path`; it equals the per-sub-edge rule.

## Real-DEM check (USGS 3DEP 1 m clip, Absaraka ND area)

64x64 fine, r=4 -> 16x16 coarse, 20 steps, n=0.05:

- NIT (higher-sill): 768 m3, 237 wet cells
- NIT (path-tracing): 794 m3, 253 wet cells
- HYB (mean bed, same coarse grid): 614 m3, 179 wet cells

NIT stores ~154 m3 more than mean-bed HYB. Path-tracing adds ~26 m3 and 16 wet cells versus higher-sill.

## Deferred

- Polynomial fits.
- Safeguarded Newton / secant inversion: not needed, the inverse is now exact.
- Union-find, Kruskal, Dijkstra, A* connectivity.
- AMR.

## Rationale

Matches ACC on flat beds, conserves mass to ~1e-7, and is fully auditable.
Differences appear only when the fine DEM contains subgrid topography.
Path-tracing is the audit switch.
