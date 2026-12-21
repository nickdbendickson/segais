# DG2 two-level local (multirate) time stepping

`segais/dg2/lts.py` — a 2-level local time-stepping (LTS) wrapper on the slope-decoupled
RKDG2 core (`scheme2d`). Built for the flood regime the deep-research study flagged: a large
calm water body carrying a thin advancing front, where the global CFL step is throttled by
the few fast front cells so the calm majority take needlessly many tiny steps.

## Scheme

Each outer step, cells are classified with the same activity mask the FV1/DG2 hybrid uses
(`hybrid._activity_mask`: wet/dry fronts + Krivodonova jumps on surface and discharge),
then dilated by a buffer. The **fine** (active + buffer) cells sub-cycle `M` small steps
`dt_c/M`; the **coarse** (calm) cells take one big step `dt_c`. `M = ceil(dt_coarse/dt_fine)`
from the two region-restricted CFLs; `buffer = ceil(CFL*M)+1` keeps a real front from
reaching the coarse/fine interface within one coarse step.

## Conservative coupling (the crux)

Osher–Sanders / Krivodonova **frozen shared-face flux**. The interface flux `PHI` is frozen
once per outer step from `U^n`, via exactly the path `operator()` takes
(`_front_first_order → limit → _wellbalanced_slopes → _assemble_faces`), and injected into
**both** levels at every coarse/fine face by `operator_inject`. The base scheme already
stores one flux per face shared by its two neighbours, so a coarse cell and its sub-cycling
fine neighbour exchange the **identical float** with opposite sign:

- coarse cell loses `dt_c·PHI/dx` across the interface (frozen `PHI` in both Heun stages);
- fine cell gains `Σ_{m=1..M} dt_f·PHI/dx = M·dt_f·PHI/dx = dt_c·PHI/dx`.

Same `PHI`, so mass telescopes to the walls exactly as in the global scheme — machine
precision. The two levels are coupled *only* through the frozen `PHI` (neither reads the
other's live interface state), so the fine sub-cycle and the coarse step are order-
independent and non-circular.

## Scope and the wetting/drying limitation

The LTS targets **fully-wet** calm domains with internal **wet-bore** fronts (a pond/reach
with a disturbance, a partially-flooded but already-wet area). The driver **defers to the
global scheme whenever any cell is dry**, so it never produces a wrong answer.

Wetting/drying + LTS is deliberately out of scope because it is genuinely hard, and the
reason is precise: the conservative coupling is a **flux** identity (telescoping shared face
fluxes), but the positivity clamp `_clamp_dry` is a **per-cell, non-flux** term. Sub-cycling
a wet/dry front fires the clamp differently from the global scheme — on a well-resolved dry
dam break the global clamp creates *exactly zero* mass, while the sub-cycled front clamps a
small but non-zero mass (and the full-array front can go unstable). Measured: global
`mass_err=0`, LTS `mass_err/vol0 ≈ 3e-4` before the deferral guard. Doing it properly needs
the front treatment of **Trahan & Dawson (2012)** (reflux the fine clamp mass onto the
coarse cell; freeze wet/dry transitions across a sub-cycle) — left as future work. The
deferral keeps the shipped scheme exactly correct on every input.

## Invariants (validated)

- **Mass conservation**: machine-exact (`mass_err` is 0, as in the global scheme).
- **Well-balancing**: machine-exact. All updates go through `operator_inject()` + the SSP-RK2
  combine — no flux is applied outside the operator — so the per-cell K18 C-property transfers
  unchanged. At rest `PHI`'s mass flux is 0 and its momentum flux equals what `operator()`
  computes there, so injecting it is identity. Verified both via the all-calm fallback
  (byte-identical to `simulate_dg2`, peak speed ~1e-15) and by forcing a non-empty fine region
  over a still sloped lake and running the coupling directly (peak speed ~2e-15).
- **Accuracy**: the interface is lagged to first order in time (frozen `PHI`), harmless
  because the buffer keeps it in calm water; a dam-break-on-a-pond matches the global DG2
  solution to ~1e-3 (the calm-interface lag), front position and peak speed within tolerance.

## Performance: an honest finding

The algorithmic win is real and measured: on a calm pond with a thin front the LTS takes
~1.6× fewer coarse/sync steps than the global solver, and each calm cell is updated ~1.6×
less often (and more with a larger wavespeed contrast, i.e. larger `M`). **But the NumPy
wall-clock is ~break-even**, because:

1. the coarse step is a full-array operation run every outer step, and
2. NumPy touches the whole array for every op regardless of the mask, so skipping work for
   calm cells cannot be expressed; cropping the fine sub-cycle to the active bounding box
   (`crop=True`) only helps when that box is small, and its gain is offset by Python per-
   sub-step overhead.

This is the same wall the Boann GPU p-adaptivity hit, from the same cause: the kernels are
**memory-traffic bound**, and the multirate step-count/traffic reduction only cashes out in a
kernel that streams and updates *just the active cells* — **active-cell compaction**. So the
LTS and the GPU-compaction work are complementary: LTS supplies the traffic reduction
(calm cells carry/stream nothing most steps); a compacted CPU/GPU kernel turns it into
wall-clock. The NumPy build here is the correct, invariant-preserving reference such a kernel
must match.

## API

- `simulate_dg2_lts(z_cell, h0, dx, sim_time, activity_thr=1e-3, Mmax=8, dt_max=5.0,
  limiter=True, crop=True)` → `(U, bed, stats)`. `stats` adds `steps` (LTS outer steps),
  `global_steps` (all-calm/all-active/M=1 fallbacks), `total_steps`, `mean_M`,
  `mean_fine_frac`, `global_steps_equiv` (the fine-dt count a global solver would need).
- `step_dg2_lts(U, bed, dt_c, fine, M, limiter=True, crop=True)` — one LTS outer step with an
  explicit fine mask (used by the coupling tests).

Falls back to a plain global `step_dg2` when the domain is all-calm (lake-at-rest →
byte-identical to `simulate_dg2`), all-active, or `M` collapses to 1.
