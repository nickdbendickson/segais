"""Compile and cache Segais's C++ kernels (segais.core, NIT) with the system C++ compiler,
with OpenMP when it is available. Respects SEGAIS_THREADS (DAMSAFETY_MF_THREADS still works).
"""
import hashlib
import os
import platform
import subprocess
import sys


class BackendError(RuntimeError):
    """A compiled backend could not be built or loaded."""


def threads_wanted() -> int:
    """SEGAIS_THREADS=N (or the older DAMSAFETY_MF_THREADS) caps cores; unset uses all."""
    v = (os.environ.get("SEGAIS_THREADS") or os.environ.get("DAMSAFETY_MF_THREADS") or "").strip()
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
