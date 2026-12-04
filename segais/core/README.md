# segais.core: the local-inertial core

Four solvers (`acc`, `coc`, `coa`, `coh`) share one staggered-grid local-inertial step.
This package was written from the project's method spec and the published papers cited below.

| solver | what it adds to `acc` | status |
|---|---|---|
| `acc` | (local inertial, fixed theta) | default |
| `coc` | upwind convection, depth ramp | for a dam break on a flat wet bed |
| `coa` | adaptive theta [S20] | experimental |
| `coh` | adaptive theta + convection | experimental |

**Field results (2026-12-04).** On two real dam breaks scored against FV1 (Absaraka at 30 and
90 m against FV1 10 m; Soukup at 8, 16, 32 and 64 m against FV1 8 m and, in the ravine, 4 m),
none of the CO solvers beat `acc` by a useful margin: paired CSI differences -0.04 to +0.01,
arrival within 10-20 min, 0-15 % more run time. The adaptive theta (`coa`, `coh`) spreads
4-9 % more area and arrives 10-20 min earlier; it cost 0.03-0.04 CSI on the flat Absaraka plain.
The convective term moved arrival by at most 10 min in the steep Soukup ravine at 8 m. Their
advantage is the analytic wet-bed shock below (Stoker). `hyb` (Froude-switched convection) was
removed: it matched `acc` within 0.002 CSI everywhere. On real terrain the accuracy lever is the
grid (NIT sub-grid and barrier scan), not the momentum term. `stats["experimental"]` is true for
`coa` and `coh`.

```python
from pathlib import Path
from segais.loaders import load_par
from segais.core import run_deck, SOLVERS

stats = run_deck(load_par("case.par"), "coh", backend="auto", out_dir=Path("out"))
```

`run_deck(deck, solver, backend="auto"|"numpy"|"cpu", out_dir=None, theta=None, threads=None)`
writes `<resroot>.max`, `.maxVc`, `.inittm`, `.maxtm` (ESRI ASCII, NODATA -9999),
`<resroot>.stats.json` and, when `0 < saveint <= sim_time`, depth snapshots
`<resroot>-NNNN.wd`. It returns the stats dict. `simulate(...)` runs the same loop and returns
the final state (`h`, `qx`, `qy`) and the tracked rasters without writing anything.

## Files

| file | contents |
|---|---|
| `params.py` | every constant, and the solver table (theta mode, convective ramp) |
| `scheme.py` | NumPy reference, vectorised, one function per stage |
| `cpu.cpp`, `cpu.py` | C++17/OpenMP build of the same stages, bit-identical to NumPy |
| `run.py` | driver: Deck in, time loop, sources, outputs, stats, applicability diagnostics |

## Method

**Grid.** Cell-centred depth `h` and bed `z` on square cells of size `dx`, row 0 north.
Face discharges per unit width: `qx` (ny, nx+1) on west faces, positive east; `qy` (ny+1, nx)
on north faces, positive south. No-data cells are walls. All arithmetic is float64.

**Momentum** (Bates, Horritt & Fewtrell 2010 [B10]; de Almeida, Bates, Freer & Souvignet 2012
[A12]). For each face between cells L and R, with `hf = max(eta_L, eta_R) - max(z_L, z_R)`
(no flow if `hf <= 1e-3 m` or a cell is no-data), `hf` capped at 10 m in friction and pressure,
`S = (eta_R - eta_L)/dx`:

    q_w   = theta*q + (1-theta)/2 * (q_west + q_east)                  [A12]
    q_new = (q_w - g*hf*dt*S - dt*r*C) / (1 + g*dt*n_f^2*|Q| / hf^(7/3))  [B10]

with semi-implicit friction, `n_f` the mean of the two cells' Manning n and `|Q|` either
`sqrt(q^2 + qp^2)` (2D friction, `qp` the mean of the four transverse faces) or `|q|`. If the
result would flow up the surface gradient while theta < 1, the face is recomputed with theta = 1.

**Theta.** ACC and COC use a fixed theta (default 0.7). COA and COH use the adaptive factor
of Sridharan et al. (2020) [S20]: `theta = 1 - (dt/dx) * min(|q|/hf, sqrt(g*hf))`, clamped to
[0, 1].

**Convection** (COC, COH). First-order upwind difference of the momentum flux `F = q*u`,
`u = q/hf`, along the face direction. A dry or edge neighbour contributes `F = F_this`. It is
scaled by the depth ramp `min(1, hf/0.05)`. Only the along-face term `d(qu)/dx` is
included (the cross term `d(qv)/dy`, momentum carried around a bend, is not). The ramped change is capped at `|dt*r*C| <= 0.5*|q_w|`.

**Time step** [B10]. `dt = alpha*dx / max over wet cells (sqrt(g*h) + |u|)`, `alpha = min(cfl, 0.7)`,
`|u|` the fastest face of the cell (faces with hf > 1 cm), `dt <= initial_tstep`, and a step
never passes the next snapshot time, the next hydrograph point or `sim_time`.

**Positivity and continuity.** A cell whose outgoing volume in the step exceeds its water has
every outgoing face scaled by `h*dx^2/Vout`. Then `h -= dt/dx * div(q)` and `h = max(h, 0)`.

**Boundaries.** Edges are closed unless FREE. A FREE edge face uses the momentum update with a
ghost surface `eta_cell - |eta_cell - eta_inner|`, hf = h_cell, theta = 1, no convection, and
is forced outward. Point sources add `q(t)*dx*dt` after continuity (linear interpolation at the
step start, held outside the series). A negative source cannot remove more than the cell holds.

**Applicability criteria** (`stats["lia_check"]`, section 9b, from Cozzolino et al. 2019
[C19], arXiv 1904.12564). [C19] solves the Riemann problem of the local-inertia model (no
advection term) exactly. It finds that the model cannot dry a wet bed, that some initial
states have no solution, that a front cannot pass a large enough bed drop, and that
mechanical energy is not conserved. Its conclusion is that the full shallow-water equations
should be preferred in most practical cases, and it calls its own limits "discouragingly
severe". The checks below read the state after each step and never feed back into it:

- **Wetting front** (Sec. 7.1, Eqs. 19-20). A local-inertia wetting front is a shock with
  `u_F = sqrt(g*h_F/2)`, so the front-shock height is `h_F = 2*u_F^2/g`. The front is accepted
  only if `u_F <= u_lim = sqrt(g*h_lim/2)`, with `h_lim = 0.02 m` (`u_lim` = 0.313 m/s).
  `u_F` is the median local front speed over the cells wetted after t = 0. Reported as
  `front_speed_mps`, `front_shock_height_m`, `front_speed_limit_mps`, `front_cells` and
  `front_ok`.
- **Spurious head change** (Sec. 7.2, Eq. 60). Across a face with flow from cell 1
  (upstream) to cell 2: `dH/h1 = F1^2/2 * (beta^2 - 2*beta)/(1 - beta)^2`, where
  `beta = (z2 - z1)/h1` and `F1 = |u1|/sqrt(g*h1)`. Each face with `h1 > H_CHECK` (0.1 m)
  keeps its largest `|dH/h1|` over time. Eq. 60 is a subcritical step relation, so it is
  applied only where `F1 < 1` and the rise can be passed without choking,
  `beta <= 1 + F1^2/2 - 1.5*F1^(2/3)` (specific energy). A choked subcritical face
  scores 0 and a supercritical face is counted separately (next item).
  Past the choke point the denominator `(1 - beta)^2` goes to zero and the ratio means
  nothing (it read 8e7 on one test deck before this guard). `rel_head_change` is the
  95th percentile (`REL_HEAD_PCT`) of the per-face values, so a handful of faces cannot
  decide the verdict; `rel_head_change_max` and `head_faces` are reported alongside. The
  case is accepted only if `rel_head_change <= 0.05`.
- **Supercritical faces** (Sec. 7.2). The model has no supercritical regime, and Eq. 60
  says nothing there. `supercritical_faces_pct` is the share of checked faces where
  `F1 >= 1` held at some time. The case is accepted only if it is at most 5 %
  (`SUPERCRITICAL_PCT_MAX`). It judges the computed flow, so it cannot see a supercritical
  state the solver failed to reach (see Known limits).
- **Bed drop** (Sec. 7.2, from Eq. 44 with `F = F_w`). No solution exists when
  `z1 - z2 > 1.56*h1`. `drop_faces` counts the faces where this held at some time with
  `h1 > H_CHECK`. It is report-only, because a gridded bed makes every face a step.
- **Receding fronts** (Secs. 3 and 8). The model cannot dry a wet bed. `receding_cells`
  counts the cells that went from `h > H_CHECK` to `h < H_DRY`. It is report-only.
- `max_face_froude` (information only) is the largest face Froude number in cells deeper
  than `H_CHECK`.
- `verdict` is "ok" only if `front_ok`, `rel_head_change <= 0.05` and
  `supercritical_faces_pct <= 5`. Otherwise it is
  "use SWE (FV1) for this case", with `reasons`.

The thresholds live in `params.py` (`H_CHECK`, `H_LIM`, `REL_HEAD_MAX`, `REL_HEAD_PCT`,
`SUPERCRITICAL_PCT_MAX`, `DROP_RATIO`).
`cpu.cpp` receives `H_CHECK` and `DROP_RATIO` through `Config`, so the two builds cannot
disagree. The arrays behind the checks are computed identically in both builds, so
`lia_check` is bit-identical too.

### References

- [B10] Bates, P.D., Horritt, M.S. & Fewtrell, T.J. (2010). A simple inertial formulation of the
  shallow water equations for efficient two-dimensional flood inundation modelling.
  J. Hydrology 387, 33-45.
- [A12] de Almeida, G.A.M., Bates, P., Freer, J.E. & Souvignet, M. (2012). Improving the
  stability of a simple formulation of the shallow water equations for 2-D flood modeling.
  Water Resour. Res. 48, W05528.
- [S20] Sridharan, B. et al. (2020). Explicit expression of weighting factor for improved
  estimation of numerical flux in local inertial models. Water Resour. Res. 56, e2020WR027357.
- [C19] Cozzolino, L., Cimorelli, L., Della Morte, R., Pugliano, G., Piscopo, V. & Pianese, D.
  (2019). Flood propagation modeling with the Local Inertia Approximation: theoretical and
  numerical analysis of its physical limitations. Adv. Water Resour. 133, 103422.

## Bit identity and determinism

The C++ build matches the NumPy reference bit for bit (state, rasters, stats) at any thread count.
The tests check this. The rules that make it hold:

- the same expressions in the same order, compiled with `-ffp-contract=off` and no fast-math;
- every min, max and clamp is the same select (`a >= b ? a : b` and `np.where(a >= b, a, b)`), so
  ties and signed zeros resolve identically;
- `hf^(7/3) = hf*hf*cbrt(hf)`, where the cube root starts from an integer-bit seed
  (`bits/3 + 0x2A9F7893782DA1CE`, ~3 % error) and takes 4 Newton steps. Only integer ops and
  correctly rounded IEEE `+ * / sqrt` are used. It is within 1 ulp of the true cube root on
  (1e-3, 10]. NumPy's `power`/`cbrt` may use SIMD library code that differs from libm, so they
  are not used;
- the only order-dependent reductions are sums (volume, edge outflow). They run left to right
  within each row, then over the rows in order (NumPy: `cumsum`). Maxima are order-free;
- sources are applied in Python on the shared `h` array for both builds.

## Measured accuracy (tests in `segais/tests/test_core_analytic.py`)

Stoker wet-bed dam break (h 1.0 / 0.1 m, frictionless, dx = 2.5 m, t = 60 s), relative L1
error in depth:

| acc | coa | coc | coh |
|---|---|---|---|
| 0.151 | 0.151 | 0.016 | 0.078 |

Without advection (acc, coa), the middle state is too high (0.63 m against 0.40 m) and the
shock is too slow. With advection, the middle state depends on theta: coc gives 0.25 / 0.41 /
0.47 / 0.51 m for theta 0.5 / 0.7 / 0.9 / 1.0. The q-form momentum equation is not
conservative across a shock, so coc's good score at theta 0.7 is partly the A12 diffusion
cancelling that error. coh sets theta near 1 on most faces and lands near the theta = 1 value.

Ritter dry-bed front (h0 = 1 m, t = 40 s, front at h > 1 mm) against `2*sqrt(g*h0)*t` = 250.6 m:
acc -66 %, coa -69 %, coc -42 %, coh -67 %.

Manning normal depth (theta = 1 ACC, slope 1e-3, n = 0.03, q = 0.5 m^2/s): matches
`(q n / sqrt(S))^(3/5)` = 0.639226 m to about 1e-15.

## Choices beyond the spec

1. **Theta keyword.** `Deck` has no `theta` field and the .par loader rejects the keyword, so theta
   comes from `run_deck(..., theta=)`, then a `deck.theta` attribute if one is set, then 0.7.
2. **CFL default.** `alpha = min(deck.cfl, 0.7)`. The deck always carries a cfl, and the loaders
   default it to 0.5, so 0.5 is the effective default rather than the spec's 0.7.
3. **Missing theta neighbour.** Interior faces always have both neighbours in the face array,
   since edge faces are faces too (0 when closed). Only edge faces lack one, and they use
   theta = 1.
4. **Convective neighbours.** Edge faces, closed or FREE, count as missing (`F = F_this`) in
   the upwind difference. At `q == 0`, `C = 0`.
5. **Which hf where.** The capped hf goes only into friction and pressure. The adaptive theta,
   the convective `u`, the ramps, the Froude number and the velocity outputs use the uncapped hf.
6. **FREE edges.** 2D friction uses the mean of the cell's own two transverse faces, since only
   those exist at the edge. The friction n is the cell's own. If the inner neighbour is no-data,
   the inner surface is the cell's own bed, as on a 1-cell-wide grid. "Taken as outward" means
   `|q_prev|`. On a flat lake at rest the ghost surface equals the cell surface, so a FREE edge
   does not drain a lake at rest.
7. **Edge-face velocity.** For dt and `.maxVc`, an edge face's hf is the cell depth.
8. **Output times.** The step lands exactly on snapshot times (`saveint` multiples, only when
   `0 < saveint <= sim_time`), on every hydrograph time point of any source, and on `sim_time`.
   `massint` and `physicalinflow` are ignored.
9. **Sources.** Several sources in one cell apply in deck order. A source on a no-data cell or
   off the grid is an error. `vol_in` records the volume actually added:
   `(h_new - h_old)*dx^2`.
10. **Raster tracking.** Max depth, max speed and arrival are sampled at t = 0 and after every
    step. `.maxtm` is the first time the maximum was reached, and -9999 where the cell never
    held water. `.inittm` uses `h > inittm_depth` (strict). Both are written in **hours**
    (seconds before 2026-12-04).
11. **Stats.** Added keys: `initial_volume_m3`, `threads` and `lia_check`. `backend` is
    "numpy" or "cpu".
12. **No-data input.** No-data cells get `z = 0` and `n = 0` internally (never read through a
    face), and any start depth there is dropped.
13. **Applicability criteria (section 9b).**
    - **Front speed.** A cell's local front speed is `dx / (t_cell - t_earliest)`.
      `t_cell` is the first time the cell held more than `H_DRY` (tracked separately from
      `.inittm`, so a deck's `inittm_depth` does not change it). `t_earliest` is the earliest
      such time among its four neighbours that were wet before it (t = 0 counts). This is the
      arrival-time gradient along its steepest direction. With no cell wetted after t = 0
      there is no front: `front_speed_mps` is `null` and `front_ok` is true.
    - **`u1` in Eq. 60** is cell 1's speed normal to the face: the faster of its two x faces
      for an x face, and likewise in y (the face-speed rule of `.maxVc`). Only interior
      faces with `q != 0` are checked, with upstream chosen by the sign of q.
    - **`drop_faces`** counts distinct faces flagged at any time.
    - **`receding_cells`** counts cells that, at some sample after holding `h > H_CHECK`,
      held `h < H_DRY`.

## Known limits (from the tests)

- The Stoker middle state depends on theta. The q-form momentum equation with
  `hf = max(eta) - max(z)` is not conservative across a shock: COC gives 0.25 / 0.41 / 0.47 / 0.51 m
  at theta 0.5 / 0.7 / 0.9 / 1.0 against an exact 0.396 m. ACC without convection gives 0.63 m.
- A FREE edge does not drain a flat lake at rest (the ghost slope is zero). It needs a bed or surface
  slope toward the edge.
- The verdict misses a wet-bed dam break on a flat bed for every solver but COC (Stoker case: no
  wetting front, `beta = 0` on every face), even though the depth error there is 2-15 %. The exact
  middle state is supercritical (Fr 1.18), but ACC, COA and COH settle on a subcritical one, so
  under 2 % of their faces count as supercritical. COC reaches it (31 % of faces) and is flagged.
  The same holds at lab scale: on a 0.4 m dam break over a 0.02 m wet bed, ACC is 0.27 m off a
  shallow-water reference and passes (1.1 % of faces supercritical).
- The Ritter dry-bed front lags the exact front by 40-69 % at 40 s. The verdict rejects it
  (median front speed 2.0-4.0 m/s against u_lim = 0.31 m/s).
- On steep (>3 %) supercritical releases ACC/COC are unstable: use FV1.
