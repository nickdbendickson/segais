# segais/kernel

The NIT subgrid reference solver and the shared build helper. The local-inertial solvers
(ACC, COC, COA, COH) live in `segais/core/`.

| File | What it is |
|---|---|
| `nit_tables.py` | Exact Nithila-style volume and common-edge face-area tables (paper Eqs. 10–11), and the exact closed-form surface-from-volume inverse. |
| `engine_nit_ref.py` | NumPy reference local-inertial step on the Nithila tables, plus no-data walls, FREE edges and the positivity limiter. |
| `nit_connectivity.py` | Face depths: the slope rule (default), the per-sub-edge rule, the older higher-sill rule, and the 4-connected flood-fill trace (same result as per-sub-edge; kept as a cross-check). |
| `cpu_kernels_nit.cpp`, `nit_backend.py` | OpenMP C++ build of the NIT step, bit-identical to the NumPy step for every face rule and friction; also the per-step speed and storage scan and the run-loop bookkeeping (depth, maxima, arrival), so the CPU run does no per-cell NumPy work between steps. |
| `cpu_backend.py` | `compile_cached`: compiles a C++ kernel once per source, compiler and flags into `~/.cache/segais`, and finds OpenMP (Homebrew libomp on a Mac). Picks CXX/`c++`/`g++`/`clang++` via a standard-library smoke compile so a header-less `c++` falls back to `g++`. |
| `NIT_BASELINE.md` | The frozen NIT reference formulation. |

`segais run deck --solver nit` (`--backend auto|cpu|numpy`, `--face-rule slope|subedge|sill|strip|strip_lin`,
`--nit-friction compound|mean`, `--theta-min T` / `--slope-gate S_LO S_HI` / `--no-slope-gate`,
`--path` for the flood-fill trace on NumPy).

**Current NIT defaults (since 2026-12-05):** face rule `slope`, friction `compound`, theta blend
`theta_min 0.7`, bed-slope gate `(0.002, 0.005)`, hidden-barrier scan and channel sinuosity on
with a fine DEM. `--theta-min 0 --no-slope-gate` gives the 2026-12-04 behaviour. The sections
below record when each default came in.
Writes `run.max`, `run.maxVc`, `run.inittm` (arrival, hours, `h > inittm_depth`), `run.maxtm`
(time of maximum, hours), `run.stats.json`, and depth snapshots `run-NNNN.wd` every `saveint` s
when `0 < saveint <= sim_time`. `r=1` is plain local-inertial on the DEM; a
TOML deck can give `domain.dem_fine` and `domain.r` for the subgrid.

Remaining optional steps: polynomial fits (paper form), a Metal build, and a full connected-component
check inside each coarse cell.

## Face rule and friction (2026-12-03; the face-rule default became `slope` on 2026-12-04)

- **Face rule `subedge`** (the default from 2026-12-03 to 2026-12-04; now the slope rule's
  base, see below). Each fine sub-edge k of a face carries depth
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
- **Face level on sloping cells (`--face-rule slope`, default since 2026-12-04).** A coarse
  cell holds one level, which on a slope is its surface at the cell centre; at the downstream
  face the real surface is lower by about half the cell's fall. The old rule (`subedge`) put
  the higher cell's level on the face, overstating the face depth by about S*dx/2 and conveying
  too fast: on the Soukup ravine (1-2 % slope) NIT at 16 m arrived 1.2 h early 11 km down.
  `slope` lowers the face level by half the fall of the mean bed from the upstream cell to the
  downstream one, never below the mean of the two surfaces (`nit_connectivity.face_drop`; the
  lowest sub-cell is not used: on flat ground it is a ditch or a pit). Results against FV1:

  | case | CSI subedge -> slope | median arrival subedge -> slope |
  |---|---|---|
  | Soukup 16 m (vs FV1 8 m, 12 h) | 0.640 -> 0.647 | 40 -> 10 min early |
  | Soukup 32 m | 0.524 -> 0.554 | 60 -> 40 min early |
  | Soukup 64 m | 0.424 -> 0.445 | 50 -> 10 min early |
  | Absaraka 30 m (vs FV1 10 m, 12 h) | 0.786 -> 0.798 | 20 min early -> 0 |
  | Absaraka 90 m | 0.695 -> **0.659** | 10 min early -> 20 min late |

  Straight test channel at 50 m cells: water-surface error -0.061 -> -0.040 m; meander -0.063
  -> -0.053 m. The one loss is Absaraka at 90 m, where a 90 m cell's mean bed folds in roads
  and field relief. On the Soukup lake plain NIT is still 1-3 h early past km 12 (it was 2-6 h).
  `--face-rule subedge` gives the old rule.
- **Theta blend + bed-slope gate (default since 2026-12-05).** Two changes on top of the
  slope rule. (1) The old face discharge in the momentum update is blended with the parallel
  face one cell upstream, q -> theta q + (1 - theta) q_up, with the adaptive weight of
  Sridharan et al. (2020), theta = 1 - (dt/dx) min(|q|/h, sqrt(g h)), clipped to [0.7, 1]
  (as in Nithila Devi & Kuiry 2024, Eq. 7-8; de Almeida et al. 2012). It damps the
  local-inertial checkerboard and slows the spurious early front in steep reaches.
  (2) The slope rule's drop is scaled by the face's mean-bed slope S0 = |dz_mean| / dx:
  0 below 0.002 (the face falls back to `subedge`), 1 above 0.005, linear between. On a
  gentle valley the half-fall drop at 60-90 m cells is comparable to the depth of a shallow
  front and starved it. Results against FV1 (CSI; median arrival):

  | case | slope | slope + theta + gate |
  |---|---|---|
  | Soukup corridor 16 m (vs FV1 8 m, 12 h) | 0.647; 10 min early | **0.682**; on time |
  | Soukup corridor 32 m | 0.554; 40 min early | **0.575**; 20 min early |
  | Soukup corridor 64 m | 0.445; 10 min early | 0.441; 10 min early |
  | Soukup ravine box 16/32/64 m (vs FV1 4 m, 4 h) | 0.604 / 0.436 / 0.392 | 0.622 / 0.454 / 0.394 |
  | Absaraka 30/60/90 m (vs FV1 10 m, 12 h) | 0.779 / 0.751 / 0.685 | 0.792 / 0.756 / 0.697 |

  On the Soukup lake plain the front at km 17 moves from 3.8 h to 2.3 h early at 16 m; on
  Absaraka the 60/90 m front goes from 30-60 min late to on time. About 10 % more wall time.
  `--theta-min 0` and `--no-slope-gate` (or `domain.theta_min = 0`, `domain.slope_gate =
  false`) give the previous behaviour. Also available, off by default: `--thin-cap` /
  `--thin-slope` (cap downhill sub-edge depths at the upstream cell's mean wet depth: the
  strongest ravine lever but it hurts broad valleys) and `--fric-seed` (no measurable effect).
- **FREE edges** drain through the cell's own outer face with the same face rule and
  friction as an inner face (before: the cell's mean depth, which backed water up from an
  outlet channel in a wide cell). Only edge cells holding water are visited, so a flood
  that has not reached the edge costs nothing there.
