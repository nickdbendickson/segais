"""Fine-grid geometry, line helpers and a GeoJSON line reader (standard library only)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FineGrid:
    """A north-up fine raster: row 0 is the northern row, as in an ASCII grid."""
    ny: int
    nx: int
    dx: float            # fine pixel size (m)
    r: int               # fine pixels per coarse cell side
    xll: float = 0.0
    yll: float = 0.0

    def __post_init__(self):
        if self.r < 1 or self.ny % self.r or self.nx % self.r:
            raise ValueError(f"fine grid {self.ny}x{self.nx} is not divisible by r={self.r}")
        if not self.dx > 0.0:
            raise ValueError("dx must be positive")

    @property
    def nyc(self) -> int:
        return self.ny // self.r

    @property
    def nxc(self) -> int:
        return self.nx // self.r

    @property
    def dxc(self) -> float:
        return self.dx * self.r

    def rowcol(self, x, y):
        """Fractional (row, col) of map points; pixel centres sit at k + 0.5."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        return (self.yll + self.ny * self.dx - y) / self.dx, (x - self.xll) / self.dx

    def xy(self, row, col):
        """Map coordinates of pixel centres."""
        row = np.asarray(row, float)
        col = np.asarray(col, float)
        return self.xll + (col + 0.5) * self.dx, self.yll + (self.ny - row - 0.5) * self.dx

    def inside(self, row, col):
        return (row >= 0) & (row < self.ny) & (col >= 0) & (col < self.nx)


def densify(xy: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along a polyline no further apart than `step`.

    Returns (points (m, k), chainage (m,)). Extra columns (z, ...) are interpolated linearly.
    """
    xy = np.asarray(xy, float)
    if xy.ndim != 2 or xy.shape[0] < 2 or xy.shape[1] < 2:
        raise ValueError("a line needs at least two (x, y) vertices")
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0.0:
        raise ValueError("line has zero length")
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    si = np.linspace(0.0, s[-1], n)
    keep = np.concatenate([[True], seg > 0.0])       # drop repeated vertices
    out = np.column_stack([np.interp(si, s[keep], xy[keep, k]) for k in range(xy.shape[1])])
    return out, si


def line_cells(grid: FineGrid, xy: np.ndarray) -> np.ndarray:
    """Ordered 4-connected chain of fine pixels under a polyline, clipped to the grid.

    Each pixel appears once per pass; consecutive pixels share an edge, so a slot cut
    along the chain cannot leak through a diagonal.
    """
    pts, _ = densify(xy, grid.dx * 0.25)
    row, col = grid.rowcol(pts[:, 0], pts[:, 1])
    rc = np.column_stack([np.floor(row), np.floor(col)]).astype(np.int64)
    rc = rc[grid.inside(rc[:, 0], rc[:, 1])]
    if len(rc) == 0:
        return np.zeros((0, 2), np.int64)
    chain = [tuple(rc[0])]
    for a, b in rc[1:]:
        pr, pc = chain[-1]
        if (a, b) == (pr, pc):
            continue
        # quarter-pixel sampling moves at most one pixel per step; a diagonal move gets
        # the corner pixel that keeps the chain edge-connected
        while (pr, pc) != (a, b):
            if pr != a and pc != b:
                pc += 1 if b > pc else -1
            elif pr != a:
                pr += 1 if a > pr else -1
            else:
                pc += 1 if b > pc else -1
            chain.append((pr, pc))
    return np.array(chain, np.int64)


def read_lines(path: str | Path) -> list[dict]:
    """Read LineString / MultiLineString features from a GeoJSON file.

    Returns [{"xy": (m, 2 or 3) array, "properties": {...}}]. Coordinates must already be
    in the raster's projected CRS; no reprojection is done.
    """
    with open(path) as f:
        doc = json.load(f)
    feats = doc.get("features", [doc] if doc.get("type") == "Feature" else [])
    out = []
    for ft in feats:
        geom = ft.get("geometry") or {}
        props = ft.get("properties") or {}
        kind = geom.get("type")
        parts = ([geom["coordinates"]] if kind == "LineString"
                 else geom["coordinates"] if kind == "MultiLineString" else [])
        for part in parts:
            a = np.asarray(part, float)
            if a.ndim == 2 and a.shape[0] >= 2:
                out.append({"xy": a, "properties": props})
    return out
