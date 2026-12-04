"""Crests on cell faces.

A coarse cell holds one water level, so a levee or road crest that falls inside a cell
does not hold water back: the cell fills from one side and spills out of the other.
Raising the fine DEM does not help either, because the barrier still sits inside the cell.
Here a crest line is moved onto the nearest chain of coarse-cell faces and its elevation is
written as a minimum spill level for those faces. The fine DEM and the cell volume tables
are not touched.

`barrier_scan` finds the same problem without a mapped line. For each coarse cell it
computes the level water must reach to cross the cell west-east and north-south through
the fine pixels (a minimax, or bottleneck, path). Where that level is above what the
cell's faces allow, the cell contains a barrier the tables cannot see.
"""
from __future__ import annotations

import numpy as np

from .finegrid import FineGrid, densify


def empty_crests(grid: FineGrid):
    """(crest_x, crest_y) filled with -inf: no face is raised."""
    return (np.full((grid.nyc, grid.nxc + 1), -np.inf),
            np.full((grid.nyc + 1, grid.nxc), -np.inf))


def _window_max(z, row, col, half):
    ny, nx = z.shape
    out = np.empty(len(row))
    for k, (a, b) in enumerate(zip(row, col)):
        j, i = int(np.floor(a)), int(np.floor(b))
        w = z[max(0, j - half):min(ny, j + half + 1), max(0, i - half):min(nx, i + half + 1)]
        out[k] = np.nanmax(w) if w.size and np.isfinite(w).any() else -np.inf
    return out


def line_to_faces(grid: FineGrid, xy: np.ndarray, zline: np.ndarray):
    """Move a line onto coarse-cell faces.

    xy    : (m, 2) densified points, zline : (m,) crest level at those points.
    Returns a list of (kind, j, i, z): kind "x" is faces_x[j, i] (between columns i-1 and i
    in row j), kind "y" is faces_y[j, i] (between rows j-1 and j in column i). The faces
    form an unbroken chain along cell corners, so no gap is left for water to pass, and
    each face takes the highest crest level of the stretch of line it replaces.
    """
    row, col = grid.rowcol(xy[:, 0], xy[:, 1])
    nj = np.clip(np.rint(row / grid.r), 0, grid.nyc).astype(np.int64)
    ni = np.clip(np.rint(col / grid.r), 0, grid.nxc).astype(np.int64)
    # runs of points that share a corner
    change = np.flatnonzero((np.diff(nj) != 0) | (np.diff(ni) != 0)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(nj)]])
    mids = (starts + ends - 1) // 2
    faces = []
    for a in range(len(starts) - 1):
        k0, k1 = mids[a], mids[a + 1]
        zmax = float(np.max(zline[k0:k1 + 1]))
        j, i = int(nj[starts[a]]), int(ni[starts[a]])
        j2, i2 = int(nj[starts[a + 1]]), int(ni[starts[a + 1]])
        # the line point where the corner changes decides which way round a diagonal goes
        kc = starts[a + 1]
        pr, pc = 0.5 * (row[kc - 1] + row[kc]) / grid.r, 0.5 * (col[kc - 1] + col[kc]) / grid.r
        while (j, i) != (j2, i2):
            dj = (j2 > j) - (j2 < j)
            di = (i2 > i) - (i2 < i)
            if dj and di:
                # corner (j+dj, i) or (j, i+di): take the one nearer the line
                move_j = np.hypot(pr - (j + dj), pc - i) <= np.hypot(pr - j, pc - (i + di))
            else:
                move_j = bool(dj)
            if move_j:
                faces.append(("x", min(j, j + dj), i, zmax))
                j += dj
            else:
                faces.append(("y", j, min(i, i + di), zmax))
                i += di
    return [f for f in faces
            if (f[0] == "x" and 0 <= f[1] < grid.nyc) or (f[0] == "y" and 0 <= f[2] < grid.nxc)]


def crest_line(grid: FineGrid, z: np.ndarray, xy: np.ndarray, crest_z: float | None = None,
               search_px: int = 1, stat: str = "max"):
    """Faces and levels for one crest line.

    Crest level, in order of preference: `crest_z` (one surveyed level for the whole line),
    the line's own z values (a third coordinate column), or the fine DEM sampled in a window
    of +/- `search_px` pixels around the line (the top of the embankment as surveyed).
    `stat` chooses how DEM samples become the level of a face: "max" (the default, nothing
    leaks below the surveyed crest) or "min" (the lowest point of that stretch, for a
    crest that should overtop at its sag).
    """
    if stat not in ("max", "min"):
        raise ValueError('stat must be "max" or "min"')
    pts, _ = densify(np.asarray(xy, float), grid.dxc / 8.0)
    if crest_z is not None:
        zl = np.full(len(pts), float(crest_z))
    elif pts.shape[1] >= 3:
        zl = pts[:, 2]
    else:
        row, col = grid.rowcol(pts[:, 0], pts[:, 1])
        zl = _window_max(z, row, col, int(search_px))
    if stat == "min":
        faces = line_to_faces(grid, pts[:, :2], -zl)
        return [(k, j, i, -v) for k, j, i, v in faces]
    return line_to_faces(grid, pts[:, :2], zl)


def apply_faces(crest_x: np.ndarray, crest_y: np.ndarray, faces) -> int:
    """Raise crest_x / crest_y in place. Returns the number of faces that went up."""
    n = 0
    for kind, j, i, zc in faces:
        a = crest_x if kind == "x" else crest_y
        if zc > a[j, i]:
            a[j, i] = zc
            n += 1
    return n


def _through(blocks: np.ndarray) -> np.ndarray:
    """Lowest level at which the first column of each block connects to the last column.

    blocks: (..., r, r). Relaxation of cost = max(z, lowest neighbouring cost), started from
    the first column; it converges to the minimax path level of every pixel.
    """
    r = blocks.shape[-1]
    cost = np.full(blocks.shape, np.inf)
    cost[..., :, 0] = blocks[..., :, 0]
    for _ in range(r * r):
        nb = np.full(blocks.shape, np.inf)
        nb[..., 1:, :] = np.minimum(nb[..., 1:, :], cost[..., :-1, :])
        nb[..., :-1, :] = np.minimum(nb[..., :-1, :], cost[..., 1:, :])
        nb[..., :, 1:] = np.minimum(nb[..., :, 1:], cost[..., :, :-1])
        nb[..., :, :-1] = np.minimum(nb[..., :, :-1], cost[..., :, 1:])
        new = np.minimum(cost, np.maximum(blocks, nb))
        if np.array_equal(new, cost):
            break
        cost = new
    return cost[..., :, -1].min(axis=-1)


def face_inverts(z: np.ndarray, grid: FineGrid):
    """Lowest point of every coarse face profile, from the fine DEM alone.

    A face profile is the higher of the two fine pixels on either side of the face, pixel
    by pixel. Returns (fx (nyc, nxc + 1), fy (nyc + 1, nxc)). On the outer edge the profile
    is the edge pixels themselves.
    """
    r, nyc, nxc = grid.r, grid.nyc, grid.nxc
    zz = np.where(np.isfinite(z), z, np.inf)
    b = zz.reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3)        # (nyc, nxc, row, col)
    west, east = b[..., :, 0], b[..., :, -1]
    north, south = b[..., 0, :], b[..., -1, :]
    fx = np.empty((nyc, nxc + 1))
    fx[:, 1:-1] = np.maximum(east[:, :-1], west[:, 1:]).min(axis=-1)
    fx[:, 0] = west[:, 0].min(axis=-1)
    fx[:, -1] = east[:, -1].min(axis=-1)
    fy = np.empty((nyc + 1, nxc))
    fy[1:-1, :] = np.maximum(south[:-1, :], north[1:, :]).min(axis=-1)
    fy[0, :] = north[0, :].min(axis=-1)
    fy[-1, :] = south[-1, :].min(axis=-1)
    return fx, fy


def barrier_scan(z: np.ndarray, grid: FineGrid):
    """Barriers hidden inside coarse cells.

    Returns a dict of coarse arrays:
      through_we, through_ns : level needed to cross the cell west-east / north-south
      leak_we, leak_ns       : that level minus the level at which the cell's two opposite
                               faces both open (their lowest pixels); > 0 means water crosses
                               the cell in the model before it could on the ground
      side_we, side_ns       : 0 if the barrier is nearer the west / north face, else 1
    """
    r, nyc, nxc = grid.r, grid.nyc, grid.nxc
    zz = np.where(np.isfinite(z), z, np.inf)
    b = zz.reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3)        # (nyc, nxc, row, col)
    t_we = _through(b)
    t_ns = _through(b.transpose(0, 1, 3, 2))
    fx, fy = face_inverts(z, grid)
    leak_we = t_we - np.maximum(fx[:, :-1], fx[:, 1:])
    leak_ns = t_ns - np.maximum(fy[:-1, :], fy[1:, :])
    # which side: the column (row) whose lowest pixel is highest is the ridge line
    ridge_col = np.argmax(b.min(axis=-2), axis=-1)
    ridge_row = np.argmax(b.min(axis=-1), axis=-1)
    side_we = (ridge_col >= r / 2).astype(np.int8)
    side_ns = (ridge_row >= r / 2).astype(np.int8)
    fin = np.isfinite(t_we) & np.isfinite(t_ns)
    return {"through_we": t_we, "through_ns": t_ns,
            "leak_we": np.where(fin, leak_we, 0.0), "leak_ns": np.where(fin, leak_ns, 0.0),
            "side_we": side_we, "side_ns": side_ns}


def faces_from_scan(scan: dict, min_height: float = 0.15):
    """Faces to raise so that each hidden barrier higher than `min_height` holds water.

    The barrier's crossing level goes onto the face it is nearer to.
    """
    faces = []
    for j, i in zip(*np.nonzero(scan["leak_we"] > min_height)):
        faces.append(("x", int(j), int(i + scan["side_we"][j, i]), float(scan["through_we"][j, i])))
    for j, i in zip(*np.nonzero(scan["leak_ns"] > min_height)):
        faces.append(("y", int(j + scan["side_ns"][j, i]), int(i), float(scan["through_ns"][j, i])))
    return faces
