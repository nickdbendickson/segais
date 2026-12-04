# segais/kernel

The NIT subgrid reference solver and the shared build helper. The local-inertial solvers
(ACC, COA, COC, COH, HYB) live in `segais/core/`.

| File | What it is |
|---|---|
| `nit_tables.py` | Exact Nithila-style volume and common-edge face-area tables (paper Eqs. 10–11), and the exact closed-form surface-from-volume inverse. |
| `engine_nit_ref.py` | NumPy reference local-inertial step on the Nithila tables, plus no-data walls, FREE edges and the positivity limiter. |
| `nit_connectivity.py` | Face depths: the per-sub-edge rule (default), the older higher-sill rule, and the 4-connected flood-fill trace (same result as per-sub-edge; kept as a cross-check). |
| `cpu_kernels_nit.cpp`, `nit_backend.py` | OpenMP C++ build of the NIT step, bit-identical to the NumPy step for every face rule and friction; also the per-step speed and storage scan and the run-loop bookkeeping (depth, maxima, arrival), so the CPU run does no per-cell NumPy work between steps. |
| `cpu_backend.py` | `compile_cached`: compiles a C++ kernel once per source, compiler and flags into `~/.cache/segais`, and finds OpenMP (Homebrew libomp on a Mac). |
| `NIT_BASELINE.md` | The frozen NIT reference formulation. |

`segais run deck --solver nit` (`--backend auto|cpu|numpy`, `--face-rule subedge|sill`,
`--nit-friction compound|mean`, `--path` for the flood-fill trace on NumPy).
Writes `run.max`, `run.maxVc`, `run.inittm` (arrival, hours, `h > inittm_depth`), `run.maxtm`
(time of maximum, hours), `run.stats.json`, and depth snapshots `run-NNNN.wd` every `saveint` s
when `0 < saveint <= sim_time`. `r=1` is plain local-inertial on the DEM; a
TOML deck can give `domain.dem_fine` and `domain.r` for the subgrid.

Remaining optional steps: polynomial fits (paper form), a Metal build, and a full connected-component
check inside each coarse cell.

## Face rule and friction (defaults since 2026-12-03)

- **Face rule `subedge`.** Each fine sub-edge k of a face carries depth
  `max(eta_f - z_k, 0)` with `eta_f = max(eta_left, eta_right)`, so a slot or channel through
  a face conveys as soon as water stands above its own bed. The older `sill` rule kept the
  whole face shut until one side topped its highest sub-edge. With one water level per cell
  the flood-fill trace (`--path`) reaches every pixel below that level, so it gives the same
  depths; it is kept as an audit switch.
- **Friction `compound`.** The face uses `h = sum(d) dx_f / dx` and the conveyance depth
  `K = sum(d^(5/3)) dx_f / dx`, with the friction term `g dt n^2 |q| h / K^2`. The steady
  discharge is then `K sqrt(S) / n`, the sum of the sub-edge conveyances (van Ormondt et al.,
  2025). The older `mean` form, `g dt n^2 |q| / h^(7/3)`, under-conveys a face wet over a
  fraction f of its width by f^(2/3). On a face wet across its full width with one depth the
  two forms are equal.
- **Time step.** Besides `cfl * dx / max(sqrt(g h), face speed)`, the step is held to
  `cfl * sqrt(A_store / (g h_f))` on every wet face, where `A_store` is the smaller wet plan
  area of the two cells at the face level. A channel that fills a small part of a wide cell
  stores over less than dx^2 and would otherwise slosh between cells (seen at r=25 with a
  channel split along a row boundary). On fully wet cells this is the usual limit.
- **Hidden barriers (default since 2026-12-04).** With a fine DEM and no `face_crests`, the
  run scans each coarse cell for a barrier that crosses it (a road or embankment at least
  `crest_min_height`, default 0.15 m, above both opposite faces) and puts its crossing
  level on the nearer face (SegaisGrid `auto_crests`). Without it a road that runs through a
  cell holds no water. On the Absaraka dam break (12 h, scored against FV1 at 10 m) it
  raised CSI from 0.56 to 0.75 at 30 m and from 0.34 to 0.63 at 90 m. Cutoffs tried there:
  0.05 m 0.757 / 0.640 (30 m / 90 m), 0.15 m 0.747 / 0.634, 0.3 m 0.712 / 0.584,
  0.6 m 0.651 / 0.479, 1.0 m 0.577 / 0.396. A culvert under such a road is closed unless
  a culvert line opens it (`segais condition`). Turn off with `domain.auto_crests = false`
  or `--no-auto-crests`; `stats.json` reports what the scan raised.
- **Dry start (since 2026-12-04).** A cell with no start depth starts at its lowest
  sub-cell. Before, it started at the coarse DEM, so a block-mean coarse DEM began the run
  with a film of water over the low part of every cell. A start depth is still measured
  from the coarse DEM.
- **Channel sinuosity (default since 2026-12-04).** With a fine DEM the run measures how much
  the channel meanders inside each coarse cell (SegaisGrid `cell_sinuosity`: flow tree on the
  fine DEM, channel where the upstream area is at least `channel_area`, default 1 km2, path
  length over the shortest 8-connected path across three coarse cells) and multiplies the
  cell's Manning n by sinuosity ** `sinuosity_exponent` (default 1.5). A coarse cell sends
  water across its faces in straight lines at the valley slope, so where the bends are
  smaller than about three cells it conveys too much and the flood arrives early (van
  Ormondt et al. 2025, Eq. 26). On a test meander at 50 m cells it brings the water-surface
  error to that of a straight channel. On the Absaraka dam break (12 h against FV1 at 10 m,
  with the barrier scan) CSI went from 0.747 to 0.786 at 30 m and from 0.634 to 0.695 at
  90 m, and the median arrival from 30 to 20 min early at 30 m and from 50 to 10 min early
  at 90 m. Turn off with `domain.sinuosity = false` or `--no-sinuosity`; `stats.json`
  reports the cells and the largest factor.
- **FREE edges** drain through the cell's own outer face with the same face rule and
  friction as an inner face (before: the cell's mean depth, which backed water up from an
  outlet channel in a wide cell). Only edge cells holding water are visited, so a flood
  that has not reached the edge costs nothing there.
