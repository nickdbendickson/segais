"""Multi-core CPU backend for Segais HYB kernels.

Compiles cpu_kernels_hyb.cpp (which includes kernels_hyb.metal) with the system
C++ compiler and OpenMP when available. Respects DAMSAFETY_MF_THREADS.
"""
import ctypes
import hashlib
import os
import platform
import subprocess
import sys

import numpy as np

from .backends import BackendError, Spec


def threads_wanted() -> int:
    """DAMSAFETY_MF_THREADS=N caps cores; unset uses os.cpu_count()."""
    v = os.environ.get("DAMSAFETY_MF_THREADS", "").strip()
    if v:
        try:
            return max(1, int(v))
        except ValueError:
            pass
    return max(1, os.cpu_count() or 1)


def _openmp_flags():
    """Return (compile_flags, link_flags) that enable OpenMP, or ([], []) if unavailable."""
    sets = [( ["-fopenmp"], ["-fopenmp"] )]
    if sys.platform == "darwin":
        for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
            lib = os.path.join(prefix, "lib")
            if os.path.isdir(lib):
                sets.append((
                    ["-Xpreprocessor", "-fopenmp", f"-I{os.path.join(prefix, 'include')}"],
                    ["-L" + lib, "-lomp"],
                ))
    cxx = os.environ.get("CXX", "c++")
    for cflags, lflags in sets:
        try:
            r = subprocess.run(
                [cxx, "-fsyntax-only", "-xc++", "-"] + cflags,
                input=b"int main(){return 0;}",
                capture_output=True,
                timeout=10,
            )
            if r.returncode == 0:
                return cflags, lflags
        except (OSError, subprocess.TimeoutExpired):
            continue
    return [], []


def build_hyb_cpu(spec: Spec, log=None) -> str:
    """Compile the HYB CPU library; return path to the .so/.dylib. Cached by source hash."""
    sources = [spec.cpu_source]
    if getattr(spec, "extra_sources", ()):
        sources.extend(spec.extra_sources)
    metal = getattr(spec, "kernel_source", None) or getattr(spec, "metal_source", None)
    here = os.path.dirname(os.path.abspath(spec.cpu_source))
    shim = os.path.join(here, "mf_shim.h")
    blobs = []
    for p in sources + ([metal] if metal else []) + ([shim] if os.path.isfile(shim) else []):
        if p and os.path.isfile(p):
            with open(p, "rb") as f:
                blobs.append(f.read())
    h = hashlib.sha256(b"".join(blobs)).hexdigest()[:16]
    cache = os.path.join(
        os.path.expanduser("~/.cache/segais"),
        f"hyb-{h}-{platform.machine()}.so",
    )
    if os.path.isfile(cache):
        return cache
    os.makedirs(os.path.dirname(cache), exist_ok=True)

    cxx = os.environ.get("CXX", "c++")
    cflags, lflags = _openmp_flags()
    cmd = [
        cxx, "-shared", "-fPIC", "-O3", "-std=c++17",
        "-ffp-contract=off",
        "-I", here,
    ] + cflags + [spec.cpu_source, "-o", cache] + lflags
    if log:
        log("compiling HYB CPU: " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise BackendError(
            "HYB CPU compile failed:\n" + (r.stderr or r.stdout or "no output")
        )
    return cache


class HybCpuBackend:
    """ctypes wrapper around the compiled HYB CPU library (OpenMP multi-core)."""

    kind = "cpu"

    def __init__(self, spec: Spec, log=None):
        self.spec = spec
        self.path = build_hyb_cpu(spec, log)
        self.lib = ctypes.CDLL(self.path)
        self.lib.mf_run_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(spec.params_cls),
            ctypes.c_int,
        ]
        self.lib.mf_run_batch.restype = ctypes.c_int
        if hasattr(self.lib, "mf_threads"):
            self.lib.mf_threads.argtypes = [ctypes.c_int]
            self.lib.mf_threads.restype = ctypes.c_int
            self.threads = max(1, int(self.lib.mf_threads(threads_wanted())))
        else:
            self.threads = threads_wanted()
        self.device = f"CPU ({self.threads} cores, C++ OpenMP)"
        self.arrays: dict[str, np.ndarray] = {}

    def allocate(self, layout):
        """layout: [(name, dtype, count)] -> dict of arrays."""
        self.arrays = {}
        for name, dtype, count in layout:
            self.arrays[name] = np.zeros(count, dtype=dtype)
        return self.arrays

    def run_batch(self, params, nsteps: int):
        """Run nsteps. Pointer table is passed to the compiled entry point."""
        ptrs = (ctypes.c_void_p * len(self.arrays))(
            *[a.ctypes.data_as(ctypes.c_void_p) for a in self.arrays.values()]
        )
        self.lib.mf_run_batch(ptrs, ctypes.byref(params), int(nsteps))

    def close(self):
        """Release library and buffer references. Safe to call more than once."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.lib = None
        self.arrays = {}
