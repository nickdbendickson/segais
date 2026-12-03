"""Minimal deckio adapter for Segais.

Provides the constants and readers that engine_hyb.py expects, implemented
so the hybrid kernel can run without the full Boann package.
"""
import os

import numpy as np

G = 9.80665
ALPHA = 0.7
DRY_M = 1e-3
MAX_HFLOW = 10.0
VEL_MIN_DEPTH_M = 0.01
NODATA = -9999.0


class EngineError(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


def _read_asc(path, shape=None):
    hdr = {}
    with open(path) as f:
        for _ in range(6):
            pos = f.tell()
            parts = f.readline().split()
            if len(parts) != 2 or parts[0][0].isdigit() or parts[0][0] == "-":
                f.seek(pos)
                break
            hdr[parts[0].lower()] = float(parts[1])
        data = np.loadtxt(f, ndmin=2)
    ny, nx = int(hdr["nrows"]), int(hdr["ncols"])
    dx = hdr["cellsize"]
    if data.size != ny * nx:
        raise ValueError("grid size mismatch")
    if shape is not None and (ny, nx) != tuple(shape):
        raise ValueError("shape mismatch")
    xll = hdr.get("xllcorner", hdr.get("xllcenter", 0.0) - 0.5 * dx)
    yll = hdr.get("yllcorner", hdr.get("yllcenter", 0.0) - 0.5 * dx)
    return data.reshape(ny, nx), xll, yll, dx, hdr.get("nodata_value", NODATA)


def _write_asc(path, a, xll, yll, dx, fmt="%.3f"):
    header = (
        "ncols {}\nnrows {}\nxllcorner {:.6f}\nyllcorner {:.6f}\n"
        "cellsize {:.6f}\nNODATA_value {:g}".format(
            a.shape[1], a.shape[0], xll, yll, dx, NODATA
        )
    )
    np.savetxt(path, a, fmt=fmt, header=header, comments="")


def read_par(path):
    par = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            p = line.split(None, 1)
            par[p[0].lower()] = p[1].strip() if len(p) > 1 else True
    return par


def read_bdy(path):
    out = {}
    with open(path) as f:
        lines = [ln.strip() for ln in f]
    i = 1
    while i < len(lines):
        name = lines[i]
        i += 1
        if not name or i >= len(lines):
            continue
        p = lines[i].split()
        i += 1
        n = int(float(p[0]))
        unit = p[1].lower() if len(p) > 1 else "seconds"
        scale = {"hours": 3600.0, "days": 86400.0}.get(unit, 1.0)
        vals, ts = [], []
        for _ in range(n):
            v, t = lines[i].split()[:2]
            vals.append(float(v))
            ts.append(float(t) * scale)
            i += 1
        out[name] = (np.asarray(ts), np.asarray(vals))
    return out


def read_bci(path):
    pts, free = [], set()
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            k = p[0].upper()
            if k == "P" and len(p) >= 5 and p[3].upper() == "QVAR":
                pts.append((float(p[1]), float(p[2]), p[4]))
            elif k in ("N", "S", "E", "W") and len(p) >= 4 and p[3].upper() == "FREE":
                free.add(k)
    return pts, free


def read_bci_levels(path):
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            k = p[0].upper()
            if k in ("N", "S", "E", "W", "P") and len(p) >= 4:
                kind = p[3].upper()
                if kind == "FREE":
                    out.append((k, float(p[1]), float(p[2]), kind, None))
                elif kind == "HFIX" and len(p) >= 5:
                    out.append((k, float(p[1]), float(p[2]), kind, float(p[4])))
                elif kind == "HVAR" and len(p) >= 5:
                    out.append((k, float(p[1]), float(p[2]), kind, p[4]))
    return out
