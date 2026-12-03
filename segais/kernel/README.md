# segais/kernel

Compiled HYB (Froude-switched local-inertial / convective) kernels, copied unchanged from
DWR_Plugins branch `swe/hyb-compiled`, commit `8a5a2de5` (Boann 8.4.0),
`DamSafety_Core/boann/hydro/`.

| File | What it is |
|---|---|
| `kernels_hyb.metal` | Single kernel source for the HYB scheme (one GPU thread per cell/face, row-wise time-step reduction). Metal path written but never compiled or run. |
| `mf_shim.h` | Vendored Metal-to-C++ shim (from Boann 8.4.0) so the CPU build needs no Boann include path. |
| `cpu_kernels_hyb.cpp` | CPU (C++) build of `kernels_hyb.metal`, compiled with the system C++ compiler at first use. |
| `cpu_kernels_hyb_f32.cpp` | Float-precision wrapper around `cpu_kernels_hyb.cpp` that mirrors Metal's float arithmetic for testing. |
| `hyb_backend.py` | Backend spec (`HYB_SPEC`) tying the kernel and CPU sources together and dispatching them. |
| `engine_hyb.py` | HYB solver driver: NumPy reference, compiled-backend path, depth-cutoff CFL, checkpoints and outputs. |
| `nit_tables.py` | Exact Nithila-style volume and common-edge face-area tables (paper Eqs. 10–11). |
| `engine_nit_ref.py` | Minimal NumPy reference local-inertial step that uses the Nithila tables. |
| `nit_connectivity.py` | Minimal face filter: zero the face if the higher sill blocks both sides. |
| `backends.py` / `deckio.py` | Local adapters so the HYB kernels can be imported without the full Boann tree. |

## Solver selection

`segais run --solver hyb|nit` (default `hyb`).

- **HYB** — production path. Compiled kernels (CPU OpenMP + Metal), face-depth CFL (1 cm floor), Absaraka-ready. Froude-switched blend (FR_LOW=0.25, FR_HIGH=0.75, fixed θ=0.7).
- **NIT** — subgrid reference. Exact volume/face tables, optional fine DEM + coarsening factor `r` via TOML (`domain.dem_fine`, `domain.r`). NumPy only. Faces are filtered by `nit_connectivity` (higher-sill block). `r=1` degenerates to plain local-inertial.

Example: `segais/examples/nit_fine_dem.toml` (r=2 channel).

## Remaining optional steps

- **Polynomial fits** — paper uses 2nd/3rd-degree fits for face area vs elevation and elevation vs volume. Exact tables are preferred for auditability; a poly option can be added later for paper-faithful comparison.
- **Compiled NIT path** — Metal/CPU kernels only after the NumPy reference is frozen as the desired behavior. No compile work started.
- **Full path-tracing connectivity** — the current filter is a conservative higher-sill test; a true connected-component check inside each coarse cell is optional.

## Standalone status

`backends.py` and `deckio.py` are local adapters. The HYB CPU build is self-contained:
`mf_shim.h` is vendored next to `cpu_kernels_hyb.cpp`, and `cpu_backend.py` compiles
the library on first use with `-I` pointing at this directory. No Boann tree is
needed on the include path. The Metal path is still written but has not been
compiled or run (macOS + `--backend metal`). The NumPy reference paths for both
solvers run without a compiled library.
