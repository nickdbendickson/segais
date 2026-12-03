# segais/kernel

Compiled HYB (Froude-switched local-inertial / convective) kernels, copied unchanged from
DWR_Plugins branch `swe/hyb-compiled`, commit `8a5a2de5` (Boann 8.4.0),
`DamSafety_Core/boann/hydro/`.

| File | What it is |
|---|---|
| `kernels_hyb.metal` | Single kernel source for the HYB scheme (one GPU thread per cell/face, row-wise time-step reduction). Metal path written but never compiled or run. |
| `cpu_kernels_hyb.cpp` | CPU (C++) build of `kernels_hyb.metal`, compiled with the system C++ compiler at first use. |
| `cpu_kernels_hyb_f32.cpp` | Float-precision wrapper around `cpu_kernels_hyb.cpp` that mirrors Metal's float arithmetic for testing. |
| `hyb_backend.py` | Backend spec (`HYB_SPEC`) tying the kernel and CPU sources together and dispatching them. |
| `engine_hyb.py` | HYB solver driver: NumPy reference, compiled-backend path, depth-cutoff CFL, checkpoints and outputs. |

## Not yet standalone

`hyb_backend.py` and `engine_hyb.py` still import Boann's shared modules as relative imports:
`backends` (the Metal/CPU loader that compiles and caches the `.so`/`.dylib`, imported by both)
and `deckio` (deck reading, imported by `engine_hyb.py`). Neither is in this folder. A fully standalone Segais needs a thin adapter that replaces those imports
(or vendors `backends.py`) before these files can run on their own.
