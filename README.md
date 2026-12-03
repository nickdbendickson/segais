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

Drop the compiled hybrid kernel into `segais/kernel/` and call it from `cli.py`.
