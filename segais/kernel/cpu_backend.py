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


def cache_dir() -> str:
    d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
                     "segais")
    os.makedirs(d, exist_ok=True)
    return d


def compile_cached(tag: str, main_source: str, hashed: list, log=None) -> str:
    """Compile main_source into a shared library cached under ~/.cache/segais.

    The cache key hashes every file in `hashed` (sources and headers), the compiler, the
    flags and the machine, so a changed header or compiler rebuilds. The library is
    written to a private temporary name and renamed into place, so two runs starting
    at once (parallel lanes) never load a half-written file.
    """
    cxx = os.environ.get("CXX", "c++")
    cflags, lflags = _openmp_flags()
    base = ["-shared", "-fPIC", "-O3", "-std=c++17", "-ffp-contract=off",
            "-I" + os.path.dirname(os.path.abspath(main_source))]
    h = hashlib.sha256()
    for p in hashed:
        if p and os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(f.read())
    h.update(" ".join([cxx] + base + cflags + lflags).encode())
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out = os.path.join(cache_dir(), f"{tag}-{h.hexdigest()[:16]}-{platform.machine()}{ext}")
    if os.path.isfile(out):
        return out
    tmp = f"{out}.{os.getpid()}.tmp"
    cmd = [cxx] + base + cflags + [main_source, "-o", tmp] + lflags
    if log:
        log(f"compiling {tag} CPU: " + " ".join(cmd))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        raise BackendError(f"{tag} CPU compile could not start ({cxx}): {e}")
    if r.returncode != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise BackendError(f"{tag} CPU compile failed:\n" + (r.stderr or r.stdout or "no output"))
    os.replace(tmp, out)
    if not cflags and log:
        log(f"{tag} CPU: no OpenMP found for {cxx}; the library runs on one core")
    return out


def build_hyb_cpu(spec: Spec, log=None) -> str:
    """Compile the HYB CPU library; return path to the .so/.dylib. Cached by source hash."""
    here = os.path.dirname(os.path.abspath(spec.cpu_source))
    hashed = [spec.cpu_source, os.path.join(here, "mf_shim.h")]
    hashed += list(getattr(spec, "extra_sources", ()) or ())
    metal = getattr(spec, "kernel_source", None) or getattr(spec, "metal_source", None)
    if metal:
        hashed.append(metal)
    return compile_cached("hyb", spec.cpu_source, hashed, log)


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
        """Release the host arrays. The shared library stays loaded."""
        self.arrays = {}
