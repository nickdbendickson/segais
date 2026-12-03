"""Minimal backends adapter for Segais.

Provides the Spec / SHIM / BackendError surface that hyb_backend.py expects.
Actual compilation of kernels_hyb.metal is still performed by a full backends
implementation (or by the C++ build path). Calling MetalBackend or CpuBackend
raises BackendError until that loader is present.
"""
import os


class BackendError(RuntimeError):
    pass


class Spec:
    """Kernel specification used by hyb_backend.HYB_SPEC."""

    def __init__(self, name, metal_source, shim, cpu_source, kernels, params_cls, plan):
        self.name = name
        self.metal_source = metal_source
        self.shim = shim
        self.cpu_source = cpu_source
        self.kernels = kernels
        self.params_cls = params_cls
        self.plan = plan
        self.extra_sources = ()


# Placeholder shim path; the real Metal/CPU loader supplies the actual shim.
SHIM = os.path.join(os.path.dirname(__file__), "shim.metal")


class MetalBackend:
    def __init__(self, spec, log=None):
        raise BackendError(
            "Metal backend not available in the Segais adapter; "
            "compile kernels_hyb.metal on a Mac or use the CPU build"
        )


class CpuBackend:
    def __init__(self, spec, log=None):
        raise BackendError(
            "CPU backend compilation not available in the Segais adapter; "
            "a full backends loader (or pre-built library) is required to run the compiled kernels"
        )
