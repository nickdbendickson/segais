# segais.core: the local-inertial core

Five solvers (`acc`, `coa`, `coc`, `coh`, `hyb`) share one staggered-grid local-inertial step.
This package was written from the project's method spec and the published papers cited below.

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

**Theta.** ACC, COC and HYB use a fixed theta (default 0.7). COA and COH use the adaptive factor
of Sridharan et al. (2020) [S20]: `theta = 1 - (dt/dx) * min(|q|/hf, sqrt(g*hf))`, clamped to
[0, 1].

**Convection** (COC, COH, HYB). First-order upwind difference of the momentum flux `F = q*u`,
`u = q/hf`, along the face direction. A dry or edge neighbour contributes `F = F_this`. It is
scaled by a ramp: COC/COH `min(1, hf/0.05)`, HYB `clamp((Fr - 0.25)/0.5, 0, 1)` on the face
Froude number. The ramped change is capped at `|dt*r*C| <= 0.5*|q_w|`.

**Time step** [B10]. `dt = alpha*dx / max over wet cells (sqrt(g*h) + |u|)`, `alpha = min(cfl, 0.7)`,
`|u|` the fastest face of the cell (faces with hf > 1 cm), `dt <= initial_tstep`, and a step
never passes the next snapshot time, the next hydrograph point or `sim_time`.

**Positivity and continuity.** A cell whose outgoing volume in the step exceeds its water has
every outgoing face scaled by `h*dx^2/Vout`. Then `h -= dt/dx * div(q)` and `h = max(h, 0)`.

**Boundaries.** Edges are closed unless FREE. A FREE edge face uses the momentum update with a
ghost surface `eta_cell - |eta_cell - eta_inner|`, hf = h_cell, theta = 1, no convection, and
is forced outward. Point sources add `q(t)*dx*dt` after continuity (linear interpolation at the
step start, held outside the series). A negative source cannot remove more than the cell holds.

**Applicability diagnostics** (`stats["lia_check"]`, after Cozzolino et al. 2019 [C19]). They
read the state after each step and never feed back into it: `max_face_froude`,
`wet_area_fr_gt_0_5_m2`, `front_speed_ratio`, `head_rise_m`, `drop_faces` and a `verdict`
("ok" or "use SWE (FV1) for this case") with its `reasons`. They are proxies, to be replaced
by the paper's own criteria.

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

| acc | coa | coc | coh | hyb |
|---|---|---|---|---|
| 0.151 | 0.151 | 0.016 | 0.078 | 0.096 |

Without advection (acc, coa), the middle state is too high (0.63 m against 0.40 m) and the
shock is too slow. With advection, the middle state depends on theta: coc gives 0.25 / 0.41 /
0.47 / 0.51 m for theta 0.5 / 0.7 / 0.9 / 1.0. The q-form momentum equation is not
conservative across a shock, so coc's good score at theta 0.7 is partly the A12 diffusion
cancelling that error. coh sets theta near 1 on most faces and lands near the theta = 1 value.

Ritter dry-bed front (h0 = 1 m, t = 40 s, front at h > 1 mm) against `2*sqrt(g*h0)*t` = 250.6 m:
acc -66 %, coa -69 %, coc -42 %, coh -67 %, hyb -40 %.

Manning normal depth (theta = 1 ACC, slope 1e-3, n = 0.03, q = 0.5 m^2/s): matches
`(q n / sqrt(S))^(3/5)` = 0.639226 m to about 1e-15.

## Choices beyond the spec

1. **Theta keyword.** `Deck` has no `theta` field and the .par loader rejects the keyword, so theta
   comes from `run_deck(..., theta=)`, then a `deck.theta` attribute if one is set, then 0.7.
   HYB uses the same fixed theta as ACC (default 0.7), so "ACC on slow faces" holds exactly.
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
    held water. `.inittm` uses `h > inittm_depth` (strict).
11. **Stats.** Added keys: `initial_volume_m3`, `threads` and `lia_check`. `backend` is
    "numpy" or "cpu".
12. **No-data input.** No-data cells get `z = 0` and `n = 0` internally (never read through a
    face), and any start depth there is dropped.
13. **Diagnostics (section 9).**
    - A cell's Froude number is the largest over its four faces (faces with hf > 1 cm).
    - `head_rise_m` uses `H = eta + |u|^2/(2g)` with the cell speed of `.maxVc`, on interior
      faces with `q != 0`, upstream by the sign of q.
    - `drop_faces` counts distinct interior faces flagged at any time with `q != 0` and
      `|z_L - z_R|` > upstream cell depth.
    - The front speed is taken over a two-cell baseline, `2dx/|t(i+1) - t(i-1)|`, with all three
      cells wetted after t = 0, to damp the one-cell-per-step quantisation.
    - `h_ref` is the larger of the max start depth and, per source, max(Manning normal depth on
      the steepest bed slope next to it (floored at 1e-4), critical depth) at the source's peak q.
    - "Wetted area" is the cells whose max depth exceeded 1 mm.
    - `front_speed_ratio` is `null` when no cell was wetted after t = 0.
    - Integration change: the Froude, head-rise and drop checks only look at water deeper than
      `H_CHECK` = 0.1 m (`params.H_CHECK`, mirrored in `cpu.cpp`). Thin films just over 1 cm
      otherwise put Fr > 0.5 on 76–95 % of any bumpy-bed run.
    - `drop_faces` is reported but does not set the verdict. On a coarse grid every face of a
      steep smooth slope steps more than a shallow flow depth, which is not the bed
      discontinuity [C19]'s limit is about (1,500+ faces on a 4 % slope at 10 m).

## Known limits (from the tests)

- The Stoker middle state depends on theta. The q-form momentum equation with
  `hf = max(eta) - max(z)` is not conservative across a shock: COC gives 0.25 / 0.41 / 0.47 / 0.51 m
  at theta 0.5 / 0.7 / 0.9 / 1.0 against an exact 0.396 m. ACC without convection gives 0.63 m.
- HYB's Froude ramp can settle on a sub-critical middle state (h ~0.53 m where the exact Fr is 1.18).
  Less convection keeps Fr low.
- A FREE edge does not drain a flat lake at rest (the ghost slope is zero). It needs a bed or surface
  slope toward the edge.
- `front_speed_ratio` is the fastest front speed, so an early transient sets it. Read it alongside
  the Ritter lag (40–69 % behind the exact front at 40 s).
- On steep (>3 %) supercritical releases ACC/COC are unstable and the verdict says so: use FV1.
