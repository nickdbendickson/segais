# Segais

Froude-switched hybrid flood solver (local-inertial base + convective term).

Independent of Boann. Experimental.

## Interfaces

- **Compatibility**: strict LISFLOOD-FP `.par` subset
- **Primary**: TOML deck + CLI overrides
- **Later**: NetCDF/Zarr run bundles

## Usage

```bash
segais run deck.par
segais run example.toml --sim-time 86400 --cfl 0.4
```

HYB uses the compiled CPU backend by default (`--backend auto`). It falls back
to the NumPy reference, with a message, if the kernel library cannot be built
or loaded. `--backend numpy` forces the reference; `--backend cpu` requires
the compiled build.

The compiled hybrid kernel lives in `segais/kernel/` and is built on first use
from this tree alone (including a vendored `mf_shim.h`).
