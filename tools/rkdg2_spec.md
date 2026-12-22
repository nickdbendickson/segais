# Implementation-ready specification: 2D well-balanced slope-decoupled RKDG2 solver for the SWE

Target: a from-scratch Python/NumPy implementation of the second-order Runge–Kutta Discontinuous
Galerkin (RKDG2) shallow-water solver on a **uniform rectangular (square) grid**, in the
**slope-decoupled** modal form of Kesserwani, Ayog & Baú (2018) and its flood-model refinement in
LISFLOOD-FP 8.0 (Shaw, Kesserwani, Neal, Bates, Sharifian 2021).

## Primary sources (all open access)

- **[K18]** G. Kesserwani, J.L. Ayog, D. Baú (2018), *Discontinuous Galerkin formulation for 2D
  hydrodynamic modelling: Trade-offs between theoretical complexity and practical convenience*,
  CMAME 342, 710–741. DOI 10.1016/j.cma.2018.08.003.
  PDF: https://eprints.whiterose.ac.uk/132533/8/1-s2.0-S004578251830389X-main.pdf
  — **the slope-decoupled 2D-DG2; equation numbers below refer to this paper unless noted.**
- **[KL12]** G. Kesserwani, Q. Liang (2012), *Locally limited and fully conserved RKDG2 shallow
  water solutions with wetting and drying*, J. Sci. Comput. 50(1), 145–167.
  PDF: https://eprints.whiterose.ac.uk/id/eprint/79216/8/WRRO_79216.pdf
  — **the 1D RKDG2 foundation: HLL flux, explicit minmod limiter, SSP-RK2, CFL, wet/dry.**
- **[LF21]** J. Shaw, G. Kesserwani, J. Neal, P. Bates, M.K. Sharifian (2021), *LISFLOOD-FP 8.0 …
  discontinuous Galerkin … 2D hydrodynamic solvers*, Geosci. Model Dev. (arXiv:2010.02003).
  PDF: https://arxiv.org/pdf/2010.02003 — **cleanest implementation form of the 2D operators,
  Roe flux, Krivodonova localisation, generalized minmod, friction.**
- **[AKB21]** J.L. Ayog, G. Kesserwani, D. Baú (2021), *Well-resolved velocity fields using
  discontinuous Galerkin shallow water solutions* (arXiv:2104.11308).
- **[A04]** E. Audusse, F. Bouchut, M.-O. Bristeau, R. Klein, B. Perthame (2004), *A fast and stable
  well-balanced scheme with hydrostatic reconstruction for shallow water flows*, SIAM J. Sci.
  Comput. 25(6), 2050–2065 — the canonical hydrostatic reconstruction; the Kesserwani papers use
  the closely-related **Liang & Marche (2009)** depth-positivity reconstruction (see §4).
- **[CS01]** B. Cockburn, C.-W. Shu (2001), *Runge–Kutta Discontinuous Galerkin methods for
  convection-dominated problems*, J. Sci. Comput. 16(3), 173–261 — source of the DG2 CFL bound
  `1/(2p+1)` and the generalized minmod/TVB limiter.
- **[KRI04]** L. Krivodonova et al. (2004), *Shock detection and limiting with DG methods*,
  Appl. Numer. Math. 48, 323–338 — the troubled-cell shock detector used for local limiting.

> **Notation.** State vector `U = [h, qx, qy]ᵀ` with `qx = h·u`, `qy = h·v` (conventional, NOT
> pre-balanced — free surface η = h+z is used only inside the limiter and reconstruction).
> `g` = gravity. Cell `Qc = [xc−Δx/2, xc+Δx/2]×[yc−Δy/2, yc+Δy/2]`. Reference map `(x,y)→(ξ,η)`:
> `ξ = 2(x−xc)/Δx`, `η = 2(y−yc)/Δy`, so `(ξ,η) ∈ [−1,1]²` (K18 §2.1).

---

## 1. Local basis (P1 planar modal basis)

**Basis (K18 Eq. 12).** Tensor product of first-order Legendre polynomials on `[−1,1]²`,
truncated to the 3 planar modes:
```
φ0(ξ,η) = 1 ,   φ1x(ξ,η) = ξ ,   φ1y(ξ,η) = η
```
This is orthogonal over `[−1,1]²`: `∫∫φ0² = 4`, `∫∫φ1x² = ∫∫φ1y² = 4/3`, all cross-products 0.

**Planar solution (K18 Eq. 13 / LF21 Eq. 2).** Each conserved variable carries **three
coefficients** `U0c` (cell average), `U1xc` (x-slope), `U1yc` (y-slope):
```
Uh(x,y,t)|Qc = U0c(t) + ξ·U1xc(t) + η·U1yc(t)
             = U0c + (2(x−xc)/Δx)·U1xc + (2(y−yc)/Δy)·U1yc
```
Store, for the SWE, 9 coefficients per cell: `(h0,h1x,h1y, qx0,qx1x,qx1y, qy0,qy1x,qy1y)`, plus
3 time-invariant bed coefficients `(z0, z1x, z1y)`.

**Point values used by the operators.** In the slope-decoupled stencil (K18 Fig. 2) each evaluation
involves only **one** slope (this is the whole point — see §2):
```
Uh(E) = U0c + U1xc        Uh(W) = U0c − U1xc      (east/west face centres; ξ=±1, η=0)   (K18 32)
Uh(N) = U0c + U1yc        Uh(S) = U0c − U1yc      (north/south face centres; ξ=0, η=±1) (K18 33)
Uh(Gx1,2) = U0c ∓ U1xc/√3     (x-centreline Gauss pts; ξ=∓1/√3, η=0)                     (K18 34a)
Uh(Gy1,2) = U0c ∓ U1yc/√3     (y-centreline Gauss pts; ξ=0, η=∓1/√3)                     (K18 34b)
```

**Quadrature.**
- *Edge fluxes:* slope-decoupled form uses **one** flux evaluation per face, at the face centre
  `E,W,N,S` (midpoint rule along the face; the flux is constant along the face because the
  transverse slope is dropped). K18 Fig. 2.
- *Volume flux / source terms:* a **1D two-point Gauss–Legendre rule** on `[−1,1]` along each
  centreline: points `ξ = ∓1/√3`, weights `w = 1, 1` (K18 §2.2). Mapped Gauss points:
  ```
  Gx1 = (xc − Δx/(2√3), yc),  Gx2 = (xc + Δx/(2√3), yc)
  Gy1 = (xc, yc − Δy/(2√3)),  Gy2 = (xc, yc + Δy/(2√3))
  ```
- *Initialisation (full 2×2 tensor rule, K18 Eq. 17/21):* four 2D Gauss points
  `Gi = (xc ± (√3/6)Δx, yc ± (√3/6)Δy)`, each weight 1 (sum 4). Only needed if you project a smooth
  analytic IC; for flood work use the nodal initialisation in §4.

> **Standard DG2 vs slope-decoupled:** the *standard* form (K18 §2.1) uses the full 2×2 tensor
> stencil (4 corner Gauss pts, 2 Gauss pts per face) → 32 spatial ops/cell/stage. The
> **slope-decoupled** form reduces this to 12 ops (4 Riemann solves + 8 Gauss evals), ~2.6× faster,
> at no loss of order (K18 §2.2, after Eq. 42). Implement the slope-decoupled form.

---

## 2. Spatial operator (slope-decoupled semi-discrete residuals)

Integrate three independent ODEs per variable: `d/dt U0c = L0c`, `d/dt U1xc = L1xc`,
`d/dt U1yc = L1yc`. The mass matrix is diagonal (`ΔxΔy·diag(1, 1/3, 1/3)`, K18 Eq. 22); its inverse
is already folded into the operators below, so the right-hand sides `L` are ready to integrate.

Let the **Riemann fluxes at the four face centres** be
`F̃E = F̃(Uh(E⁻),Uh(E⁺))`, `F̃W`, `G̃N`, `G̃S` (x-flux `F̃` at E,W; y-flux `G̃` at N,S), where `E⁻` is
the inside limit and `E⁺` the neighbour's limit at that node (see §3–4 for reconstruction).

**Average (K18 Eq. 40 / LF21 Eq. 4a):**
```
L0c = −(1/Δx)(F̃E − F̃W) − (1/Δy)(G̃N − G̃S) + S̄0
```

**x-slope (K18 Eq. 41 / LF21 Eq. 4b):**
```
L1xc = −(3/Δx)[ F̃E + F̃W − ( F(Uh(Gx2)) + F(Uh(Gx1)) ) ] + S̄1x
```

**y-slope (K18 Eq. 42 / LF21 Eq. 4c):**
```
L1yc = −(3/Δy)[ G̃N + G̃S − ( G(Uh(Gy2)) + G(Uh(Gy1)) ) ] + S̄1y
```

Here `F(Uh(Gx1,2))`, `G(Uh(Gy1,2))` are **physical** (analytic) flux evaluations at the centreline
Gauss points (not Riemann fluxes). The physical SWE fluxes (K18 Eq. 43 / LF21):
```
F = [ qx , qx²/h + ½ g h² , qx qy/h ]ᵀ
G = [ qy , qx qy/h          , qy²/h + ½ g h² ]ᵀ
```

**Slope-decoupling, stated precisely.** `L1xc` touches **only** x-slopes: its Riemann fluxes come
from `E,W` where `Uh = U0c ± U1xc`, and its volume term from `Gx1,2` where `Uh = U0c ∓ U1xc/√3`.
No `U1yc` appears. Symmetrically for `L1yc`. This replaces the full Galerkin volume projection
(which couples both slopes through the 2×2 tensor quadrature, K18 Eqs. 29–31) with two independent
1D updates (K18 Eqs. 32–34). That is the "cheap decoupled" update.

**Bed/source contributions `S̄` (bed-slope term `S = [0, −g h ∂xz, −g h ∂yz]ᵀ`).**
Using the *slope-decoupled* bed gradients (K18 Eqs. 83–86) — this choice is what makes the **slopes**
well-balanced, not only the averages:
```
∂xz|Qc = (2/Δx) z1xc   (constant in the cell)       ∂yz|Qc = (2/Δy) z1yc
```
- **Average source `S̄0`** — midpoint rule at cell centre (K18 Eq. 39, K=0):
  ```
  S̄0 = [ 0 , −g h0c · (2 z1xc/Δx) , −g h0c · (2 z1yc/Δy) ]ᵀ
  ```
- **x-slope source `S̄1x`** — 2-pt Gauss along x-centreline (K18 Eq. 39 K=1x, scaled; only the
  x-bed-slope is used, K18 Eq. 85 — **do NOT include z1y here**, or slope well-balancing breaks):
  ```
  S̄1x = (√3/2) [ S(Uh(Gx2)) − S(Uh(Gx1)) ]   with  S = [0, −g h·(2 z1xc/Δx), 0]ᵀ
       ⇒ x-momentum component = −(2 g z1xc /Δx) · h1xc        (y-component 0)
  ```
- **y-slope source `S̄1y`** (K18 Eq. 86, only z1y used):
  ```
  S̄1y = (√3/2) [ S(Uh(Gy2)) − S(Uh(Gy1)) ]   with  S = [0, 0, −g h·(2 z1yc/Δy)]ᵀ
       ⇒ y-momentum component = −(2 g z1yc /Δy) · h1yc        (x-component 0)
  ```
  (`h(Gx2)−h(Gx1) = 2 h1xc/√3`; the `√3/2` prefactor is `3/(ΔxΔy)·(ΔxΔy·√3/6)` from the mass-matrix
  inverse × the quadrature. These coefficients were re-derived from the reference-cell quadrature
  because the published OCR mangles the sub/superscripts, but they are exactly consistent with
  K18 Eqs. 37–42 and reproduce the C-property proof of Theorem 2.)

> **Dimensional reduction check (1D, K18 Eqs. 47–48).**
> `L0c = −(1/Δx)(F̃E − F̃W) + S(Uh(xc))`,
> `L1xc = −(3/Δx)[F̃E + F̃W − (F(Gx2)+F(Gx1))] − (√3·Δx/6·?)…` → use the 2D forms above with the
> y-terms dropped.

---

## 3. Riemann flux at edges

**What the papers actually use.** [K18] and [LF21] use the **Roe** solver (LF21: "the Riemann
solver of Roe is applied … arguably the best choice with a DG2 solver for the SWE with source
terms"). [KL12] (1D) uses the **HLL** solver with explicit Toro wave speeds. **Recommendation for a
robust from-scratch build: use HLL or HLLC** (positivity-friendly at wet/dry fronts; Roe needs an
entropy fix and can give negative depths). All three are "standard choices" in this lineage.

Faces are axis-aligned, so solve a **1D normal Riemann problem** per face using the normal velocity
(`u` at E/W, `v` at N/S); the transverse momentum is passively advected.

### 3.1 Left/right states at each face (slope-decoupled reconstruction)
At the east face shared by `Qc` (left) and its east neighbour `Qc,E` (right):
```
U⁻(E) = U0c   + U1xc           (inside/left limit)
U⁺(E) = U0c,E − U1xc,E         (neighbour/right limit)
```
West/north/south analogous (K18 Eqs. 32–33, LF21). Apply the depth-positivity + well-balanced
reconstruction of §4 to these limits **before** calling the flux (producing the starred states
`U*⁻, U*⁺` and a single reconstructed bed `z*`).

### 3.2 HLL flux (KL12 Eqs. 20–23)
With left/right reconstructed states and physical fluxes `FL=F(U*L)`, `FR=F(U*R)`:
```
         ┌ FL                                              if 0 ≤ SL
F̃_HLL = ┤ ( SR·FL − SL·FR + SL·SR·(U*R − U*L) ) /(SR − SL) if SL < 0 < SR
         └ FR                                              if SR ≤ 0
```

**Wave-speed estimates (two-rarefaction / dry-bed aware, KL12 Eqs. 22–25; Toro):**
```
if hL ≤ tol (dry left):   SL = uR − 2√(g hR)
else:                     SL = min( uL − √(g hL) ,  u* − √(g h*) )

if hR ≤ tol (dry right):  SR = uL + 2√(g hL)
else:                     SR = max( uR + √(g hR) ,  u* + √(g h*) )

u*      = ½(uL + uR) + √(g hL) − √(g hR)             (KL12 Eq. 24)
√(g h*) = ½(√(g hL) + √(g hR)) + ¼(uL − uR)          (KL12 Eq. 25)
```
`tol = 1e−8` (KL12 dry-cell face threshold). `uL,uR` set to 0 when the respective depth ≤ tol.

### 3.3 HLLC (recommended alternative for the transverse momentum)
HLL smears contact/shear; HLLC restores it. Keep `SL,SR` as above, add the middle speed
```
S* = ( SL·hR(uR−SR) − SR·hL(uL−SL) ) / ( hR(uR−SR) − hL(uL−SL) )
```
and set the transverse flux component `(q_t)` using the upwinded transverse velocity:
`v* = vL if S*≥0 else vR`, i.e. `F̃_HLLC[q_t] = F̃_HLL[mass] · v*`. The mass and normal-momentum
components equal the HLL values. (Standard Toro HLLC-SWE; used in the Kesserwani GPU/FV2 line.)

### 3.4 Roe (what K18/LF21 use) — for reference/parity
Roe-average `û=(√hL uL+√hR uR)/(√hL+√hR)`, `ĉ=√(g (hL+hR)/2)`; `F̃ = ½(FL+FR) − ½ Σ |λ̂k| α̂k R̂k`
with eigenvalues `λ̂ = û∓ĉ, û`. Requires a Harten entropy fix near sonic/dry states. Prefer HLL/HLLC
unless you need bit-parity with LISFLOOD-FP.

---

## 4. Well-balancing (C-property) + depth-positivity

### 4.1 Bed representation
Bed is a **piecewise-planar** DG2 field `zh|Qc = z0c + ξ z1xc + η z1yc` (K18 Eq. 82), initialised by
the **nodal** rule (K18 Eqs. 79–81, from DEM values at the four corner nodes EN,ES,WN,WS →
face-centre nodes E,W,N,S):
```
z0c  = ½[z(E)+z(W)] = ½[z(N)+z(S)]      z1xc = ½[z(E)−z(W)]      z1yc = ½[z(N)−z(S)]
```
This makes `zh` **continuous at the four face-centre nodes** E,W,N,S (K18 Fig. 6) — the condition the
well-balanced proof needs. (In 1D it is globally continuous, K18 Eq. 53; in 2D only node-continuous.)
The flow modes are initialised identically from nodal limits (K18 Eqs. 79–81):
`U0c=½[U(E)+U(W)]`, `U1xc=½[U(E)−U(W)]`, `U1yc=½[U(N)−U(S)]`.

### 4.2 Depth-positivity / hydrostatic reconstruction at nodes (K18 Eqs. 55–57; LF21)
This is the Kesserwani/**Liang–Marche (2009)** variant of hydrostatic reconstruction (same spirit as
**Audusse 2004**). At each face node, from the two limits (e.g. east: inside `E⁻`, neighbour `E⁺`):
```
h*  = max(0, h)                       for each limit          (K18 Eq. 55–56)
(qx)* = h*·u,  (qy)* = h*·v   where u = qx/h, v = qy/h  if h > tol_hdry, else u=v=0
```
with **tol_hdry = 1e−4** for dry-cell detection (K18). Then the **bed node value is lowered** to kill
spurious momentum when still water is blocked by a wall (K18 Eq. 57 / LF21 "dummy" revision):
```
z*(node) = z(node) − max(0, −h_limit)        (per side, using that side's limit)
```
Equivalently the Audusse single-interface form: `z*_face = max(zL, zR)`,
`h*_{L,R} = max(0, ηL,R − z*_face)` with a momentum source correction `½g(h*² − h²)` on each side.
K18/LF21 use the per-node lowering above; implement that for parity.

### 4.3 Re-defining well-balanced modes after reconstruction (K18 Eqs. 91–96)
After the nodal starred values are formed, **rebuild the modes from the starred nodal limits** so the
operator still sees a balanced state (crucial — the C-property must hold for the slopes, not just the
mean, K18 §2.2.1(c)):
```
U0c = ½[U*(E⁻) + U*(W⁺)]      ( = ½[U*(N⁻)+U*(S⁺)] when no wet/dry change)   (K18 91–92)
U1xc = ½[U*(E⁻) − U*(W⁺)]     U1yc = ½[U*(N⁻) − U*(S⁺)]                      (K18 93–94)
z1xc = ½[z*(E) − z*(W)]       z1yc = ½[z*(N) − z*(S)]                        (K18 95–96)
```
These revised bed slopes feed the `S̄` terms of §2. The original cell-centre bed modes `z0c,z1xc,z1yc`
are **not** permanently overwritten — the reconstruction/re-definition is local and temporary, applied
each RK stage only for the operator evaluation (KL12 note after Eq. 27).

### 4.4 Lake-at-rest guarantee
Under still water `h+z = const`, `q=0`: the proof (K18 Theorem 2) gives `h1xc + z1xc = 0`,
`h1yc + z1yc = 0`, and with the slope-decoupled bed gradients (Eqs. 85–86) **all three operators
vanish** `L0c = L1xc = L1yc = 0`. If instead you use the naive cross-coupled bed gradient
(K18 Eqs. 83–84) only `L0c` vanishes and the discharge slopes drift (K18 Eqs. 113–115) — so use the
decoupled 85–86 form.

---

## 5. Slope limiter

Applied to the **slope coefficients only** (`U1xc`, `U1yc`), as a separate step **before each RK
stage**, after friction and BCs (LF21 §2.1.3).

### 5.1 Localisation — Krivodonova shock detector (K18 uses [KRI04]; LF21 Eq. 6)
Per face, per component, compute a normalised discontinuity magnitude. For the east/west pair of
cell `Qc` (checking the x-slope):
```
          | Uh(E⁻)|Qc − Uh(E⁺)|Qc,E |
DS_E = ───────────────────────────────────────────
        (Δx/2) · max( |U0c − U1xc/√3| , |U0c + U1xc/√3| )
```
(LF21 Eq. 6; K18/KL12 Eq. 30 give the same ratio.) Limit `U1xc` only if the cell is "troubled":
```
max(DS_E, DS_W) > M_thr
```
**Threshold `M_thr` differs between papers — flag and choose:** KL12 Eq. 29 uses `1`; LF21 uses `10`;
K18 §3 uses `100`. Larger ⇒ limiter fires less (sharper but riskier). **Standard choice: `M_thr = 10`
(LF21).** Use `1`–`10` if you see oscillations; the detector is designed to fire only at genuine
shocks.

### 5.2 Limiter function — generalized minmod (KL12 Eq. 28; LF21 Eq. 7; CS01)
When fired, replace the x-slope by
```
U1xc ← minmod( U1xc ,  U0c,E − U0c ,  U0c − U0c,W )
```
and the y-slope by `U1yc ← minmod( U1yc, U0c,N − U0c, U0c − U0c,S )`. The three-argument minmod:
```
minmod(a,b,c) = s·min(|a|,|b|,|c|)   if sign(a)=sign(b)=sign(c)=s ,   else 0
```
(zero slope if any two signs disagree; else the smallest-magnitude input — KL12 after Eq. 28).

**TVB constant M:** the generalized/TVB-modified minmod of [CS01] keeps the unlimited slope when
`|U1xc| ≤ M·Δx²` (M a TVB bound on the 2nd derivative). The Kesserwani line effectively sets the TVB
part aside (`M = 0`, i.e. pure minmod) and controls smoothness via the **Krivodonova localisation**
instead (LF21: "the choice of the slope limiter function is insignificant here as the limiting
operation is restricted to the locality of a shock"). If you want a classic TVB limiter, use
`M ≈ 20–50 m⁻¹·s⁻¹` scaled by `Δx²` as in [CS01]; default `M = 0` + localisation.

### 5.3 Limit the free surface, not the raw depth (LF21 Eq. 7 note)
To avoid terrain steps falsely triggering limiting, **limit `η = h+z` then recover `h`**:
```
(h+z)1x_limited = minmod( h1xc + z1xc , (η0_E − η0_c) , (η0_c − η0_W) )
h1xc ← (h+z)1x_limited − z1xc
```
`h1x` itself is never limited directly. Same for y and for the discharges (`qx,qy` limited directly).

---

## 6. Wetting / drying (positivity preserving)

- **Dry threshold:** `tol_hdry = 1e−4 m` for dry-cell detection (K18); velocity face threshold
  `1e−8` in the flux (KL12). A cell is dry if `h0c ≤ tol_hdry`.
- **Velocity desingularisation:** compute `u = qx/h`, `v = qy/h` only when `h > tol_hdry`; else set
  `u=v=0` and `qx=qy=0` (KL12 after Eq. 13; LF21). This prevents divide-by-near-zero.
- **Depth clamp (mass-conserving):** `h* = max(0, h)` at every reconstructed node (K18 Eqs. 55–56);
  the paired bed lowering `z* = z − max(0,−h)` (K18 Eq. 57) keeps the still-water surface flat and
  conserves the operator's balance. No water is created: clamping only removes the (tiny) negative
  overshoot that the planar reconstruction produced, and the mode re-definition (Eqs. 91–96) feeds the
  clamped values back consistently.
- **Slopes in near-dry cells:** **do not let the limiter destroy the wet/dry-front slope.** If the
  cell is dry or adjacent to a dry cell, **retain the principal slope** `U1xc ← U1xc` (skip limiting),
  because a wet/dry interface is not a shock (KL12 after Eq. 30; §5.3's η-based limiting also prevents
  false firing). This preserves 2nd-order accuracy at the front.
- **Positivity CFL:** the reconstruction + Euler sub-step keep `h ≥ 0` as long as the Courant number
  `Cr ≤ 0.5` (KL12 Eqs. 50–53; LF21). This is a *necessary* bound distinct from the DG2 stability
  bound in §7 — the chosen `Cr = 0.3` satisfies it.

---

## 7. Time integration (SSP-RK2 / Heun) and CFL

### 7.1 Two-stage SSP-RK2 (KL12 Eq. 10)
For the coefficient vector `U` (all 9 modes) with operator `L(U)` (= §2 RHS, after limiting §5 and
reconstruction §4 inside `L`):
```
U⁽¹⁾  = Uⁿ + Δt · L(Uⁿ)                         (stage 1, forward Euler)
Uⁿ⁺¹  = ½ Uⁿ + ½ ( U⁽¹⁾ + Δt · L(U⁽¹⁾) )        (stage 2, Heun / SSP-RK2)
```
Apply, in order, **each stage**: (1) friction (implicit split, §7.3), (2) BCs, (3) slope limiter §5,
(4) build well-balanced positivity-preserving reconstruction §4 and evaluate `L`. This is the
"RKDG2" method (K18 §2.1.5).

### 7.2 CFL / time-step for DG2
The RKDG stability limit for a `Pᵖ` basis with a `(p+1)`-stage RK is `CFL ≤ 1/(2p+1)` (Cockburn &
Shu [CS01]). For **DG2 (p=1)** this gives the factor **`1/(2·1+1) = 1/3 ≈ 0.333`** — this is the
origin of the DG2 CFL factor. Kesserwani uses **`Cr = 0.3`** (just under 1/3, and ≤0.5 for positivity)
in K18 (§3, "CFL = 0.25" in some tests), KL12 (`CFL=0.3`) and LF21 (`Cr=0.3`, citing CS01).

**Adaptive time step (2D, uniform grid):**
```
Δt = Cr · min(Δx, Δy) / max_over_wet_cells( |u| + √(g h) ,  |v| + √(g h) )
```
with `Cr = 0.3`. Evaluate the max over cell-average states `(h0, u=qx0/h0, v=qy0/h0)` of wet cells
(`h0 > tol_hdry`). Equivalent split form sometimes used:
`Δt = Cr / ( max(|u|+√(gh))/Δx + max(|v|+√(gh))/Δy )`. The `min(Δx,Δy)` form with the `1/3`-type
`Cr` is the one consistent with [CS01]/[LF21]; either is acceptable for a square grid where
`Δx=Δy`. **Standard choice:** `Cr = 0.3`, `min(Δx,Δy)` form.

### 7.3 Friction (optional; LF21 §2.1.3, implicit split)
Manning drag `Sf = [0, −g n² u√(u²+v²)/h^{1/3}, −g n² v√(u²+v²)/h^{1/3}]`. Integrate implicitly by
operator splitting **before each RK2 stage** (not inside `L`), updating the discharge average `q0` at
the cell centre and the discharge slopes `q1x,q1y` from Gauss-point evaluations (Kesserwani & Liang
2010 implicit scheme). Keeping friction out of `L` avoids the stiffness instability at small `h`.

---

## Implementation checklist / ordering (per RK stage)
1. Compute `Δt` from §7.2 (once per full step, from stage-1 state).
2. Friction implicit update of discharge modes (§7.3).
3. Boundary conditions (ghost cells with mirrored/transmissive modes).
4. Slope limiting §5: Krivodonova detector → generalized minmod on `η`-based depth slope + discharge
   slopes; skip near wet/dry fronts.
5. For every face: reconstruct limits (§3.1) → depth-positivity + bed lowering (§4.2) → rebuild
   well-balanced modes (§4.3) → HLL/HLLC flux (§3.2–3.3).
6. Assemble `L0c, L1xc, L1yc` (§2) with the slope-decoupled bed-slope sources (§2 `S̄`).
7. Advance the stage (§7.1). Repeat for stage 2, then combine.

## Points where papers differ / choices to make
- **Riemann solver:** K18 & LF21 = **Roe**; KL12 = **HLL**. → build **HLL/HLLC** for robustness
  (positivity), optionally Roe for parity.
- **Shock-detector threshold:** `1` (KL12) / `10` (LF21) / `100` (K18). → default **10**.
- **Bed-slope source discretisation:** naive coupled (K18 83–84) balances only means; **use the
  slope-decoupled 85–86** to balance the slopes too.
- **TVB M:** effectively `0` (pure minmod + localisation) in this lineage; set `M=0`.
- **CFL:** `0.3` (origin `1/(2p+1)=1/3`); must also satisfy `≤0.5` positivity bound — `0.3` does.
- **Dry thresholds:** `tol_hdry=1e−4` (cell), `1e−8` (face velocity).
- Published PDFs OCR-mangle sub/superscripts in Eqs. 37–42; the §2 coefficients here were
  re-derived from the reference-cell quadrature + mass matrix and verified against the C-property
  proof (K18 Thm 2). Cross-check against LF21 Eqs. 4a–4c when coding.
