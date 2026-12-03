# segais/co: the COA, COC and COH solvers

Boann's ACC (local-inertial) engine with its three CO face switches, copied unchanged from
**Boann 8.3.8** (DWR_Plugins commit `6e19bb55`, `DamSafety_Core/boann/hydro/`). That is the
parent of `3c2eac29` ("Boann 8.4.0: remove the CO and HYB solvers"), so this is the last
version that ran them.

| Solver | Switch in `Params` | What changes in `mf_face` (kernels.metal) |
|---|---|---|
| `coa` | `adaptive = 1` | Sridharan et al. (2020) adaptive θ = max(0, 1 − min(\|u\|, √(g h_f)) Δt / Δx) |
| `coc` | `convective = 1` | Implicit first-order upwind convective term, damped by min(1, h_f / 0.05 m) |
| `coh` | `hybrid = 1` | Both of the above |
| `acc` | all 0 | Plain ACC, kept as the reference for comparisons |

Files copied byte-for-byte: `engine.py`, `backends.py`, `deckio.py`, `kernels.metal`,
`cpu_kernels.cpp`, `mf_shim.h`, `ocl_shim.h`, `opencl_backend.py`, `engine_coa.py`,
`engine_coc.py`, `engine_coh.py`, `version.py`. Only `__init__.py` and this README are new.
Not copied: `kernels_cos.metal`, `kernels_cop.metal` and `kernels_coh.metal`. They were stubs
that only `#include "kernels.metal"` (COS defined `mf_face_cos` but nothing called it); the
switches above are what the CO solvers actually ran.

Backends: CPU (C++ build of `kernels.metal`, compiled at first use and cached under
`~/.cache/DamSafety/metalflood`, shared with Boann because the key is the source hash),
Metal on a Mac, OpenCL by name. The CO switches are in the shared kernel, so all three
backends run them.

```bash
python -m segais.cli run deck.par --solver coa            # or coc, coh, acc
python -m segais.cli run deck.par --solver coh --backend cpu
```

License: this is Boann code, GPL-3.0-or-later, like the HYB kernels in `segais/kernel/`.
