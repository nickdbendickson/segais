"""NumPy reference of the local-inertial core (vectorised, float64).

One function per stage: faces (with the convective term), edges, positivity,
continuity, dt/observation and volume. The C++ build in cpu.cpp mirrors every
expression here operation for operation, so the two agree bit for bit:

* every min/max/clamp is a select (`np.where(a >= b, a, b)`), never np.maximum,
  so signed zeros and ties resolve the same way in both builds;
* hf^(7/3) uses a fixed-iteration Newton cube root from an integer-bit seed (only
  integer ops and IEEE +, *, /, which round exactly), never a libm/SIMD pow;
* sums that reach the stats are taken left to right (row by row, then over rows).

Directions: the x-face routines take arrays whose axis 1 is the flow direction.
The y faces call the same routines with transposed views.
"""
import numpy as np

from .params import (DROP_RATIO, H_CHECK, CBRT_ITERS, CONV_CAP, FR_HIGH, FR_LOW, G, H_DRY, H_MAX,
                     H_RAMP, H_VEL, RAMP_DEPTH, RAMP_FROUDE, RAMP_NONE, THETA_ADAPTIVE)


# ----------------------------------------------------------------------------- helpers
def vmax(a, b):
    return np.where(a >= b, a, b)


def vmin(a, b):
    return np.where(a <= b, a, b)


def clamp(x, lo, hi):
    return np.where(x < lo, lo, np.where(x > hi, hi, x))


CBRT_MAGIC = np.uint64(0x2A9F7893782DA1CE)


def pow73(h):
    """h^(7/3) for h in (H_DRY, H_MAX]: h*h*cbrt(h).

    The cube root starts from the integer exponent trick (bits/3 + magic, ~3% error)
    and takes CBRT_ITERS Newton steps; only integer ops and IEEE +, *, / are used.
    """
    h = np.asarray(h, dtype=np.float64)
    x = (h.view(np.uint64) // np.uint64(3) + CBRT_MAGIC).view(np.float64)
    for _ in range(CBRT_ITERS):
        x = (2.0 * x + h / (x * x)) / 3.0
    return (h * h) * x


def seqsum(a) -> float:
    """Left-to-right sum: each row in order, then the row totals in order."""
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return 0.0
    if a.ndim == 1:
        return float(np.cumsum(a)[-1])
    rows = np.cumsum(a, axis=1)[:, -1]
    return float(np.cumsum(rows)[-1])


# ----------------------------------------------------------------------------- stages
def face_depth(eta, z):
    """Flow depth on the interior faces along axis 1."""
    return vmax(eta[:, :-1], eta[:, 1:]) - vmax(z[:, :-1], z[:, 1:])


def convective(q, hf, wet, r, k, dx, ramp):
    """Ramped upwind convective term r*C on the wet interior faces (r, k) (section 4).

    q, hf: values on those faces. wet: full (R, C-1) wet mask. A neighbour face that is
    dry or is not an interior face contributes F = F_this.
    """
    nf = wet.shape[1]
    u = q / hf
    F = q * u
    Fall = np.zeros(wet.shape)
    Fall[r, k] = F
    kw = k - 1
    ke = np.where(k + 1 <= nf - 1, k + 1, k)
    Fw = np.where((kw >= 0) & wet[r, kw], Fall[r, kw], F)
    Fe = np.where((k + 1 <= nf - 1) & wet[r, ke], Fall[r, ke], F)
    C = np.where(q > 0, (F - Fw) / dx, np.where(q < 0, (Fe - F) / dx, 0.0))
    if ramp == RAMP_DEPTH:
        rr = vmin(hf / H_RAMP, 1.0)                 # COC/COH: ramp by depth
    elif ramp == RAMP_FROUDE:
        fr = np.abs(u) / np.sqrt(G * hf)            # HYB: ramp by face Froude number
        rr = clamp((fr - FR_LOW) / (FR_HIGH - FR_LOW), 0.0, 1.0)
    else:
        raise ValueError(ramp)
    return rr * C


def _cap(dtC, qw):
    cap = CONV_CAP * np.abs(qw)
    return np.where(dtC > cap, cap, np.where(dtC < -cap, -cap, dtC))


def faces(eta, z, valid, nf2, q_all, qt_all, dt, dx, theta, theta_mode, ramp, fric2d):
    """New discharge on the interior faces along axis 1 (section 2).

    eta, z, valid: cells (R, C). nf2: (R, C-1) squared face Manning n.
    q_all: this direction's faces (R, C+1), previous step. qt_all: the other
    direction's faces (R+1, C), previous step. Returns (R, C-1); only wet faces
    are computed (gathered), the rest are 0.
    """
    R, Cn = eta.shape
    out = np.zeros((R, max(Cn - 1, 0)))
    if Cn < 2:
        return out
    hf_all = face_depth(eta, z)
    wet = valid[:, :-1] & valid[:, 1:] & (hf_all > H_DRY)
    r, k = np.nonzero(wet)
    if r.size == 0:
        return out
    hf = hf_all[r, k]
    hfc = vmin(hf, H_MAX)
    S = (eta[r, k + 1] - eta[r, k]) / dx
    q = q_all[r, k + 1]
    if fric2d:
        qp = (((qt_all[r, k] + qt_all[r + 1, k]) + qt_all[r, k + 1]) + qt_all[r + 1, k + 1]) * 0.25
        Q = np.sqrt(q * q + qp * qp)
    else:
        Q = np.abs(q)
    gdt = G * dt
    denom = 1.0 + gdt * nf2[r, k] * Q / pow73(hfc)
    press = G * hfc * dt * S

    if theta_mode == THETA_ADAPTIVE:
        th = 1.0 - (dt / dx) * vmin(np.abs(q) / hf, np.sqrt(G * hf))
        th = clamp(th, 0.0, 1.0)
    else:
        th = float(theta)
    qw = th * q + (1.0 - th) / 2.0 * (q_all[r, k] + q_all[r, k + 2])

    if ramp != RAMP_NONE:
        Cr = convective(q, hf, wet, r, k, dx, ramp)
        qn = (qw - press - _cap(dt * Cr, qw)) / denom
    else:
        qn = (qw - press) / denom

    # no uphill flow: redo the faces that would flow up the surface with theta = 1
    up = ((qn > 0) & (S > 0)) | ((qn < 0) & (S < 0))
    up &= (th < 1.0)
    if np.any(up):
        if ramp != RAMP_NONE:
            q1 = (q - press - _cap(dt * Cr, q)) / denom
        else:
            q1 = (q - press) / denom
        qn = np.where(up, q1, qn)
    out[r, k] = qn
    return out


def edge_face(hc, etac, etain, validc, n2, qprev, qp, dt, dx, outward_sign, fric2d):
    """FREE edge face (section 6), arrays along the edge. Returns the signed new q."""
    wet = validc & (hc > H_DRY)
    hfs = np.where(wet, hc, 1.0)
    hfc = vmin(hfs, H_MAX)
    eg = etac - np.abs(etac - etain)
    So = (eg - etac) / dx
    qo = np.abs(qprev)
    Q = np.sqrt(qo * qo + qp * qp) if fric2d else qo
    gdt = G * dt
    denom = 1.0 + gdt * n2 * Q / pow73(hfc)
    qn = (qo - G * hfc * dt * So) / denom
    qn = np.where(qn > 0, qn, 0.0)
    qn = np.where(wet, qn, 0.0)
    return qn if outward_sign > 0 else -qn


def edges(grid, h, eta, qx, qy, dt, out_qx, out_qy):
    """Fill the edge faces of out_qx/out_qy: 0 on closed sides, the FREE update elsewhere."""
    z, valid, n2c, free, fric2d, dx = grid.z, grid.valid, grid.n2c, grid.free, grid.fric2d, grid.dx
    ny, nx = h.shape
    out_qx[:, 0] = 0.0
    out_qx[:, nx] = 0.0
    out_qy[0, :] = 0.0
    out_qy[ny, :] = 0.0

    if "E" in free or "W" in free:
        qpx = (qy[:-1, :] + qy[1:, :]) * 0.5   # cell's own north + south faces
    if "N" in free or "S" in free:
        qpy = (qx[:, :-1] + qx[:, 1:]) * 0.5   # cell's own west + east faces
    for side in ("N", "S", "E", "W"):
        if side not in free:
            continue
        if side == "E":
            c, ci, s, qprev, qp = (slice(None), nx - 1), (slice(None), nx - 2), 1, qx[:, nx], qpx[:, nx - 1]
            has_in = nx >= 2
        elif side == "W":
            c, ci, s, qprev, qp = (slice(None), 0), (slice(None), 1), -1, qx[:, 0], qpx[:, 0]
            has_in = nx >= 2
        elif side == "S":
            c, ci, s, qprev, qp = (ny - 1, slice(None)), (ny - 2, slice(None)), 1, qy[ny, :], qpy[ny - 1, :]
            has_in = ny >= 2
        else:
            c, ci, s, qprev, qp = (0, slice(None)), (1, slice(None)), -1, qy[0, :], qpy[0, :]
            has_in = ny >= 2
        if has_in:
            etain = np.where(valid[ci], eta[ci], z[c])
        else:
            etain = z[c]
        qn = edge_face(h[c], eta[c], etain, valid[c], n2c[c], qprev, qp, dt, dx, s, fric2d)
        if side == "E":
            out_qx[:, nx] = qn
        elif side == "W":
            out_qx[:, 0] = qn
        elif side == "S":
            out_qy[ny, :] = qn
        else:
            out_qy[0, :] = qn


def positivity(h, qx, qy, valid, dt, dx):
    """Scale every outgoing face of a cell that would export more than it holds (in place)."""
    outW = np.where(qx[:, :-1] < 0, -qx[:, :-1], 0.0)
    outE = np.where(qx[:, 1:] > 0, qx[:, 1:], 0.0)
    outN = np.where(qy[:-1, :] < 0, -qy[:-1, :], 0.0)
    outS = np.where(qy[1:, :] > 0, qy[1:, :], 0.0)
    out = ((outW + outE) + outN) + outS
    V = (dt * dx) * out
    A = h * dx * dx
    lim = valid & (V > A)
    f = np.where(lim, A / np.where(lim, V, 1.0), 1.0)
    ny, nx = h.shape
    fx = np.ones((ny, nx + 2))
    fx[:, 1:-1] = f
    qx *= np.where(qx > 0, fx[:, :-1], fx[:, 1:])
    fy = np.ones((ny + 2, nx))
    fy[1:-1, :] = f
    qy *= np.where(qy > 0, fy[:-1, :], fy[1:, :])


def continuity(h, qx, qy, dt, dx):
    div = ((qx[:, 1:] - qx[:, :-1]) + qy[1:, :]) - qy[:-1, :]
    hn = h - (dt / dx) * div
    return np.where(hn > 0, hn, 0.0)


def edge_outflow(qx, qy, free) -> float:
    """Left-to-right sum of |q| over the FREE edge faces, sides in the order N, S, E, W."""
    sN = seqsum(np.abs(qy[0, :])) if "N" in free else 0.0
    sS = seqsum(np.abs(qy[-1, :])) if "S" in free else 0.0
    sE = seqsum(np.abs(qx[:, -1])) if "E" in free else 0.0
    sW = seqsum(np.abs(qx[:, 0])) if "W" in free else 0.0
    return ((sN + sS) + sE) + sW


def face_speeds(h, eta, z, valid, qx, qy):
    """Speed |q|/hf and Froude number on every face with hf > H_VEL (0 elsewhere).

    Edge faces use hf = h_cell. Returns ux, uy, frx, fry (face-shaped).
    """
    ny, nx = h.shape
    hc = np.where(valid, h, 0.0)

    def spd(q, hf):
        ok = hf > H_VEL
        hs = np.where(ok, hf, 1.0)
        u = np.abs(q) / hs
        return np.where(ok, u, 0.0), np.where(ok, u / np.sqrt(G * hs), 0.0)

    ux = np.empty((ny, nx + 1))
    frx = np.empty((ny, nx + 1))
    ux[:, 1:-1], frx[:, 1:-1] = spd(qx[:, 1:-1], face_depth(eta, z))
    ux[:, 0], frx[:, 0] = spd(qx[:, 0], hc[:, 0])
    ux[:, nx], frx[:, nx] = spd(qx[:, nx], hc[:, nx - 1])
    uy = np.empty((ny + 1, nx))
    fry = np.empty((ny + 1, nx))
    uy[1:-1, :], fry[1:-1, :] = spd(qy[1:-1, :], face_depth(eta.T, z.T).T)
    uy[0, :], fry[0, :] = spd(qy[0, :], hc[0, :])
    uy[ny, :], fry[ny, :] = spd(qy[ny, :], hc[ny - 1, :])
    return ux, uy, frx, fry


def _face_diag(q, hL, hR, zL, zR, uL, uR):
    """[C19] Sec. 7.2 checks on interior faces with flow, upstream depth h1 > H_CHECK.

    Returns (per-face |dH/h1| from Eq. 60, -1 where the face is not checked; bed-drop flags
    z1 - z2 > 1.56 h1). Eq. 60 is applied only to subcritical flow (F1 < 1) over a rise the
    flow can pass without choking, beta <= 1 + F1^2/2 - 1.5 F1^(2/3). A choked subcritical
    face gets 0. A supercritical face (F1 >= 1) gets +inf: the ratio has no meaning there,
    and the verdict counts those faces separately. The choke test is (s/1.5)^3 >= F1^2 with s = 1 + F1^2/2 - beta (no cube root, so the
    C++ build gives the same bits). Cell 1 is upstream by the sign of q; u1 is cell 1's
    speed normal to the face.
    """
    pos = q > 0
    h1 = np.where(pos, hL, hR)
    flow = (q != 0) & (h1 > H_CHECK)
    h1s = np.where(flow, h1, 1.0)
    z1 = np.where(pos, zL, zR)
    z2 = np.where(pos, zR, zL)
    u1 = np.where(pos, uL, uR)
    beta = (z2 - z1) / h1s
    f2 = u1 * u1 / (G * h1s)
    sp = 1.0 + f2 / 2.0 - beta
    s3 = sp / 1.5
    ok = flow & (f2 < 1.0) & (sp > 0.0) & (s3 * s3 * s3 >= f2)
    bs = np.where(ok, beta, 0.0)
    rel = np.abs(f2 / 2.0 * (bs * bs - 2.0 * bs) / ((1.0 - bs) * (1.0 - bs)))
    rel = np.where(ok, rel, np.where(flow, np.where(f2 < 1.0, 0.0, np.inf), -1.0))
    drop = flow & (z1 - z2 > DROP_RATIO * h1s)
    return rel, drop


def observe(grid, h, qx, qy, t, track):
    """Update the max/arrival rasters and the section-9 diagnostics at time t.

    Returns max(sqrt(g h) + |u|) over wet cells (0 when none is wet). The diagnostics
    only read the state.
    """
    valid, z = grid.valid, grid.z
    eta = z + h
    ux, uy, frx, fry = face_speeds(h, eta, z, valid, qx, qy)
    ucx = vmax(ux[:, :-1], ux[:, 1:])
    ucy = vmax(uy[:-1, :], uy[1:, :])
    um = vmax(ucx, ucy)
    vel = np.sqrt(ucx * ucx + ucy * ucy)
    track.vmax[...] = np.where(valid & (vel > track.vmax), vel, track.vmax)
    up = valid & (h > track.hmax)
    track.hmax[...] = np.where(up, h, track.hmax)
    track.maxtm[...] = np.where(up, t, track.maxtm)
    arr = valid & (track.inittm < 0) & (h > track.arr_depth)
    track.inittm[...] = np.where(arr, t, track.inittm)

    # section 9 diagnostics (read-only)
    frc = vmax(vmax(frx[:, :-1], frx[:, 1:]), vmax(fry[:-1, :], fry[1:, :]))
    track.frmax[...] = np.where(valid & (h > H_CHECK) & (frc > track.frmax), frc, track.frmax)
    fr_ = valid & (track.tfront < 0) & (h > H_DRY)
    track.tfront[...] = np.where(fr_, t, track.tfront)
    track.deep |= valid & (h > H_CHECK)
    track.recede |= valid & (track.deep != 0) & (h < H_DRY)
    rx, dx_ = _face_diag(qx[:, 1:-1], h[:, :-1], h[:, 1:], z[:, :-1], z[:, 1:],
                         ucx[:, :-1], ucx[:, 1:])
    ry, dy_ = _face_diag(qy[1:-1, :], h[:-1, :], h[1:, :], z[:-1, :], z[1:, :],
                         ucy[:-1, :], ucy[1:, :])
    np.maximum(track.relx[:, 1:-1], rx, out=track.relx[:, 1:-1])
    np.maximum(track.rely[1:-1, :], ry, out=track.rely[1:-1, :])
    track.dropx[:, 1:-1] |= dx_
    track.dropy[1:-1, :] |= dy_

    wet = valid & (h > H_DRY)
    if not np.any(wet):
        return 0.0
    s = np.where(wet, np.sqrt(G * h) + um, 0.0)
    return float(s.max())


def step(grid, h, qx, qy, dt):
    """One step (sections 2, 4, 5, 6 without sources). Returns (h, qx, qy, edge |q| sum)."""
    z, valid, dx = grid.z, grid.valid, grid.dx
    ny, nx = h.shape
    eta = z + h
    nqx = np.empty_like(qx)
    nqy = np.empty_like(qy)
    common = dict(dt=dt, dx=dx, theta=grid.theta, theta_mode=grid.theta_mode, ramp=grid.ramp,
                  fric2d=grid.fric2d)
    nqx[:, 1:-1] = faces(eta, z, valid, grid.nf2x, qx, qy, **common)
    nqy[1:-1, :] = faces(eta.T, z.T, valid.T, grid.nf2y.T, qy.T, qx.T, **common).T
    edges(grid, h, eta, qx, qy, dt, nqx, nqy)
    positivity(h, nqx, nqy, valid, dt, dx)
    hn = continuity(h, nqx, nqy, dt, dx)
    return hn, nqx, nqy, edge_outflow(nqx, nqy, grid.free)
