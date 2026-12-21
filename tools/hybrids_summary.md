# Three hybrid flood solvers in segais — build & test summary

Built from the published methods (see `tools/rkdg2_spec.md` for the DG2 derivation),
reusing segais/Boann machinery. Branch `claude/hybrid-solvers`, not pushed.

## What each hybrid is

| # | Name | Switches between | Lives on | Idea source |
|---|------|------------------|----------|-------------|
| 1 | **FV1/DG2** (`simulate_fv1dg2`) | 1st-order (FV1) ↔ 2nd-order (DG2) **per cell** | new DG2 core | p-adaptivity GPU study + deep-research ranking |
| 2 | **ACC/DG2** (`simulate_accdg2`) | local-inertial (ACC) ↔ full-SWE DG2 **per cell**, by Froude | new DG2 core | local-inertial (Bates/de Almeida) + DG2 |
| 3 | **HYB** (`segais run --solver hyb`) | ACC + Froude-ramped convective term | existing core | de Almeida/Sridharan convective local-inertial |

HYB is **fully integrated** (NumPy `scheme.py` + bit-matching `cpu.cpp` + params + CLI +
tests). Hybrids 1 & 2 are a validated **NumPy reference + tests** on a new `segais.dg2`
DG2 core; a bit-matching C++ port and a DG2 CLI run-path are the remaining integration
work (the DG2 grid is cell-centred modal, unlike core's staggered state, so it needs its
own kernel — a sizeable follow-up).

## The shared foundation: a from-the-papers 2D RKDG2 core (`segais/dg2`)

segais had no full-SWE DG2. Added the slope-decoupled RKDG2 of Kesserwani, Ayog & Baú
(2018) + LISFLOOD-FP 8.0: HLL flux, decoupled bed-slope well-balancing, η-based minmod
limiter with Krivodonova localisation, hydrostatic wet/dry, SSP-RK2.

**Validated (`test_dg2_core.py`, 7 tests):**
- C-property **machine-exact** (peak |u| ≈ 1e-15) on flat *and* sloped wet beds — the
  crux; it needed node-continuous (corner-built) bed modes + the decoupled bed-slope
  source (Eqs. 85–86) so the *slopes* balance, not just the means.
- Advancing wetting front on **dry** ground: mass exact (≈5e-16), depth ≥ 0, stable.
- Wet bore: stable, physical, now **mass-exact** (the depth-slope wet/dry mode
  re-definition, K18 Eqs. 91-94, removes the negative overshoot that previously leaked
  ~2e-4 of mass).
- DG2 keeps a sharper peak than FV1 on a smooth hump (its reason to exist).
- Emergent terrain in still water: stable and bounded; *resolved* emergent terrain (a
  ramp breaking the surface) is nearly balanced (drift < 0.05). *Remaining limitation:* a
  sharp **sub-grid emergent wall** in still water is only bounded, not exactly balanced --
  a single planar cell cannot represent a near-vertical waterline (standard planar-DG2
  limit; would need sub-cell wet/dry or the full interface bed-lowering).

## Hybrid test results (`test_dg2_hybrid.py`, 6 tests) and comparison

- **Well-balancing:** both hybrids keep still water exactly at rest and run **0 % DG2**
  there — no second-order effort wasted on calm water.
- **FV1/DG2** converges to full DG2 as the activity threshold → 0 and to full FV1 as it
  → ∞; mass-conserving; spends DG2 only where the field varies.
- **ACC/DG2** on a gentle subcritical pond: **0 %** cells need DG2 (all cheap ACC),
  mass exact. On a transcritical dam break it (correctly) **degrades** — local inertia
  cannot carry strong advection — which is exactly why the Froude switch promotes those
  cells to DG2.

### Headline numbers (wet dam break, t = 10 s; L1 vs full DG2)

| solver | steps | DG2-active share | L1(h) vs DG2 | mass err / vol |
|--------|------:|-----------------:|-------------:|---------------:|
| full DG2 | 230 | 100 % | 0 (ref) | +2.0e-4 |
| full FV1 | 39 | 0 % | 5.7e-2 | — |
| FV1/DG2 (thr 1e-3) | 241 | 31 % | 5.2e-2 | +5.9e-5 |
| ACC/DG2 | 1363 | 35 % | 4.1e-1 | +7.9e-3 |

**Reading it:** a shock-dominated dam break is the *worst* showcase — DG2 ≈ FV1 there
because both get limited at the bore, so FV1/DG2 saves cost with little accuracy loss but
also little to gain. The hybrids' real win (low active share **with** maintained accuracy)
is a large calm domain carrying a localised front — the flood-routing regime — where
ACC/DG2 in particular runs almost entirely in cheap mode while keeping the front sharp.

## Compiled CPU kernel (bit-identical)

`segais/dg2/cpu.cpp` is a C++17/OpenMP build of one SSP-RK2 step, loaded by
`segais/dg2/cpu.py` via ctypes and compiled with `-ffp-contract=off`. It mirrors
`scheme2d.step_dg2` operation-for-operation, so it is **bit-identical** to the NumPy
reference — the same bar the core solvers hold (`np.array_equal`, every mode, every
step). `dt` is the shared NumPy `dt_cfl`, so a whole run matches to the last bit.

All three solvers run on the kernel. The two hybrids compute their per-cell FV1 mask in
NumPy (cheap, O(cells) — the Krivodonova activity indicator for fv1dg2, the Froude switch
for accdg2) and hand it to one shared masked step `dg2_step_masked`, which forces the
masked cells to FV1 after each `_front_first_order` (exactly `hybrid._apply_fv1`). So the
heavy work is in C++ while the mask stays a one-line NumPy expression, bit-identical to
the reference.

- Parity: `segais/tests/test_dg2_cpu.py` — plain dg2 over five grid shapes (incl. 1-wide
  both ways) × limiter on/off × 10 steps and full dry/wet dam breaks; both hybrids over
  dam breaks (dry/wet) and a calm pond (heavy FV1 path). All `array_equal`, and the
  hybrids' DG2-active fractions match to the bit.
- Speed (200x300, 16 threads), bit-for-bit the same answer: dg2 ~**8x**, fv1dg2 ~**6x**,
  accdg2 ~**7x** over NumPy.
- `segais run --solver {dg2,fv1dg2,accdg2} --backend cpu` (or `auto`) uses it.
