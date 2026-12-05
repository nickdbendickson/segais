"""Minimal NumPy reference for Nithila-style subgrid local-inertial.

Ground-up. Uses exact tables from nit_tables.py.
Local-inertial step with wetted face area in momentum and volume table in continuity.

Face depths (nit_connectivity): "subedge" (default), "sill" (the old rule), or path=True
(4-connected flood fill, the same result as "subedge"). Friction: "compound" (default) or
"mean" (face_discharge).
"""
from __future__ import annotations

import numpy as np

from .nit_tables import cell_volume, cell_volume_ij, invert_eta_ij, zmean
from .nit_connectivity import face_depths, face_depths_traced, face_drop, strip_hk

G = 9.81


def _face_n(n, j, i, j2, i2):
    """Scalar Manning n, or the mean of the two coarse cells at a face."""
    if np.ndim(n) == 0:
        return float(n)
    return 0.5 * (float(n[j, i]) + float(n[j2, i2]))


def add_source_volume(eta, tables, sources, t, dt):
    """Add point-source volume. q is m²/s per unit width, as in the core decks.

    Volume added is q * dt * dx (the same conversion the core uses). A negative
    ordinate cannot extract more than the water still in the cell.
    Returns the net volume added (m³).
    """
    dx = float(tables["dx"])
    ny, nx = eta.shape
    added = 0.0
    for j, i, series in sources:
        if not (0 <= j < ny and 0 <= i < nx):
            raise ValueError(f"source cell ({j}, {i}) is outside the grid")
        if hasattr(series, "times"):
            ts = np.asarray(series.times, float)
            vals = np.asarray(series.values, float)
        else:
            ts, vals = series
            ts = np.asarray(ts, float)
            vals = np.asarray(vals, float)
        q = float(np.interp(t + 0.5 * dt, ts, vals)) if ts.size else 0.0
        dV = q * dt * dx
        V = cell_volume_ij(float(eta[j, i]), j, i, tables)
        if V + dV < 0.0:
            dV = -V
        eta[j, i] = invert_eta_ij(V + dV, j, i, tables)
        added += dV
    return added


FRICTIONS = ("compound", "mean")


def face_discharge(d, q, slope, nf, dt, dx, dx_fine, friction="compound", froude_max=0.0,
                   adv=0.0, fric_seed=False, theta_min=0.0, q_nb=0.0):
    """New unit discharge across one face from its sub-edge depths `d` (m).

    h = A / dx is the face's mean depth (wet area over the coarse width). The friction is
    implicit in |q| as in the local-inertial step, with one of two conveyances:

    - "compound" (default): K = <d^(5/3)>, the mean over the sub-edges, so a steady face
      carries q = K sqrt(S) / n, the sum of each sub-edge's Manning flow. This is
      van Ormondt et al. (2025)'s representative roughness, n_u = n <d>^(5/3) / <d^(5/3)>,
      with one n per face. Friction term g dt n^2 |q| h / K^2.
    - "mean": Manning on the mean depth, g dt n^2 |q| / h^(7/3) (NIT before 2026-12-03). A
      face wet over a fraction f of its width at uniform depth carries f^(2/3) of the
      compound flow: 34 % for one sub-edge in five.

    Both agree on a uniformly wet face. Returns 0 for a dry face.

    Experimental, off by default (2026-12-04):
    - froude_max > 0: |q| <= froude_max * h * sqrt(g * h_w), h_w = wet area / wet width
      (the hydraulic depth of the wet part of the face).

    Experimental, off by default (2026-12-05): fric_seed, theta_min / q_nb, see
    ``_face_q_from_sums``.
    """
    d = np.asarray(d, float)
    sum_d = float(np.sum(d))
    sum_d53 = float(np.sum(d ** (5.0 / 3.0)))
    nwet = int(np.count_nonzero(d > 0.0))
    return _face_q_from_sums(sum_d, sum_d53, nwet, q, slope, nf, dt, dx, dx_fine,
                             friction, froude_max, adv, fric_seed, theta_min, q_nb)


def _face_q_from_sums(sum_d, sum_d53, nwet, q, slope, nf, dt, dx, dx_fine,
                      friction="compound", froude_max=0.0, adv=0.0, fric_seed=False,
                      theta_min=0.0, q_nb=0.0):
    """Face discharge from the pre-reduced sub-edge sums.

    sum_d   = sum of sub-edge depths, sum_d53 = sum of depth^(5/3), nwet = wet sub-edges.
    This is the core shared by the direct path (``face_discharge``, which reduces the
    depths itself) and the conveyance-table path (``nit_step(conv=...)``, which reads the
    sums from a per-face depth table). Identical arithmetic either way.

    adv : convective acceleration d(qu)/dx at the face (0 for the plain local-inertial
    scheme). Added explicitly to the momentum balance like the gravity term; friction
    stays implicit. See ``_adv_term`` and ``nit_step(advection=...)``.

    Experimental, off by default (2026-12-05):
    - fric_seed: on a face whose old discharge is exactly 0 (dry last step, so newly wet),
      the |q| in the implicit friction term is the steady Manning flux for the current
      slope, K sqrt|S| / n, instead of 0. Without it a new front face takes one step with
      no friction at all. After SFINCS (van Ormondt et al. 2025), which starts a newly wet
      face from the equilibrium flux.
    - theta_min > 0: adaptive upwind blend of the old discharge (de Almeida et al. 2012
      weighting; theta from Sridharan et al. 2020 as used by Nithila Devi & Kuiry 2024,
      Eq. 7-8): q -> theta q + (1 - theta) q_nb in the numerator, theta = 1 -
      (dt/dx) min(|q|/h, sqrt(g h)), clipped to [theta_min, 1]. q_nb is the old discharge
      at the parallel face one cell upstream (by the sign of q). The friction keeps |q|.
    """
    a = sum_d * dx_fine
    if a <= 1e-9:
        return 0.0
    h = a / dx
    qf = abs(q)
    if friction == "compound":
        k = max(sum_d53 * dx_fine / dx, 1e-10)
        if fric_seed and q == 0.0 and nf > 0.0:
            qf = k * np.sqrt(abs(slope)) / nf
        fric = G * dt * nf * nf * qf * h / (k * k)
    elif friction == "mean":
        if fric_seed and q == 0.0 and nf > 0.0:
            qf = max(h, 1e-6) ** (5.0 / 3.0) * np.sqrt(abs(slope)) / nf
        fric = G * dt * nf * nf * qf / max(h, 1e-6) ** (7.0 / 3.0)
    else:
        raise ValueError(f"friction must be one of {FRICTIONS}, not {friction!r}")
    qb = q
    if theta_min > 0.0:
        th = 1.0 - dt / dx * min(abs(q) / h, np.sqrt(G * h))
        if th < theta_min:
            th = theta_min
        qb = th * q + (1.0 - th) * q_nb
    qn = (qb - dt * G * h * slope - dt * adv) / (1.0 + fric)
    if froude_max > 0.0 and nwet > 0:
        qcap = froude_max * h * np.sqrt(G * a / (nwet * dx_fine))
        if abs(qn) > qcap:
            qn = qcap if qn > 0.0 else -qcap
    return qn


# Minimum face depth (m) below which the convective term is switched off, so u = q/h
# cannot blow up on a near-dry face (standard practice for local-inertial + advection).
ADV_HMIN = 0.05


def _adv_term(q, q_up, q_dn, h, dx):
    """First-order upwind convective acceleration d(qu)/dx at a face, u = q/h.

    Non-conservative upwind on the staggered grid: the upstream neighbour face is chosen
    by the sign of q (flow direction). q_up is the face one step upstream in -x/-y, q_dn
    one step downstream. Vanishes at rest (q = 0) and is disabled on near-dry faces.
    """
    if h <= ADV_HMIN:
        return 0.0
    u = q / h
    q_nb = q_up if q >= 0.0 else q_dn
    return u * (q - q_nb) / dx


def build_conv_tables(tables, n_levels=32, depth_pad=10.0, power=1.5):
    """Per-face conveyance tables for the x- and y-faces in `tables`.

    Wraps conv_tables_proto.build_face_tables for each face set and reshapes the per-face
    ladders back to the face grid, so nit_step(conv=...) can look up a face by its (j, i)
    index. Built once at setup; see segais/kernel/conv_tables_proto.py for the why.
    """
    from .conv_tables_proto import build_face_tables
    fx = tables["faces_x"]
    fy = tables["faces_y"]
    r = fx.shape[-1]
    out = {}
    for key, f in (("x", fx), ("y", fy)):
        t = build_face_tables(f.reshape(-1, r), n_levels=n_levels,
                              depth_pad=depth_pad, power=power)
        shp = f.shape[:2]
        out[key] = {k: t[k].reshape(shp + (t[k].shape[-1],))
                    for k in ("levels", "S_h", "S_h53", "N_wet")}
    return out


def _interp_face(levels, S_h, S_h53, N_wet, z):
    """Scalar lookup of (sum_d, sum_d53, nwet) at level z for one face's ladder."""
    if z <= levels[0]:
        return 0.0, 0.0, 0.0
    nl = levels.shape[0]
    k = int(np.searchsorted(levels, z, side="right")) - 1
    if k >= nl - 1:
        k = nl - 2
    z0 = levels[k]
    z1 = levels[k + 1]
    w = (z - z0) / (z1 - z0) if z1 > z0 else 0.0
    sd = S_h[k] + w * (S_h[k + 1] - S_h[k])
    s53 = S_h53[k] + w * (S_h53[k + 1] - S_h53[k])
    nw = N_wet[k] + w * (N_wet[k + 1] - N_wet[k])
    return sd, s53, nw


def wet_depth(eta, tables):
    """Mean depth over the wet part of each cell, V / A_wet (m); 0 in a dry cell."""
    d = np.asarray(eta, float)[..., None] - tables["s"]
    pos = d > 0.0
    nw = pos.sum(axis=-1)
    sd = np.where(pos, d, 0.0).sum(axis=-1)
    return np.where(nw > 0, sd / np.maximum(nw, 1), 0.0)


def gate_weight(s0, lo, hi):
    """Bed-slope gate on the "slope" drop: 0 below bed slope lo, 1 above hi, linear
    between (a step at lo when hi <= lo)."""
    if hi <= lo:
        return 1.0 if s0 >= lo else 0.0
    w = (s0 - lo) / (hi - lo)
    return 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)


def thin_cap_depths(d, eta_l, eta_r, zm_l, zm_r, hw_l, hw_r, thin_cap, min_fall=0.0):
    """The thin-layer cap on a downhill face (nit_step(thin_cap=...)).

    The upstream cell is the one with the higher surface (left on a tie, as face_drop).
    When its mean bed is above the downstream cell's (the bed falls across the face) and
    its mean wet depth V / A_wet is below thin_cap, no sub-edge may be deeper than that
    mean wet depth. One level over a steep cell pools at the downhill end, so the
    downhill face otherwise sees about twice the real local depth (3Di documents the
    same over-estimate of the wet section on slopes and caps it below a thin-layer depth).
    min_fall (m) > 0 limits the cap to faces whose mean bed falls by at least that much
    (nit_step passes thin_slope * dx), so gentle valley faces are left alone.
    """
    if eta_l >= eta_r:
        hw, fall = hw_l, zm_l - zm_r
    else:
        hw, fall = hw_r, zm_r - zm_l
    if fall > 0.0 and fall >= min_fall and hw < thin_cap:
        return np.minimum(d, hw)
    return d


def nit_step(eta, qx, qy, tables, dt, n=0.05, path=False, face_rule="slope",
             friction="compound", froude_max=0.0, conv=None, advection=False,
             thin_cap=0.0, fric_seed=False, slope_gate=None, theta_min=0.0,
             thin_slope=0.0):
    """One local-inertial step.

    eta : (ny, nx) free-surface
    qx  : (ny, nx+1) x-discharge
    qy  : (ny+1, nx) y-discharge
    tables : from build_tables
    path : if True, use the 4-connected flood-fill face depths (same result as "subedge")
    face_rule : "slope" (default), "subedge" or "sill" (see nit_connectivity)
    friction : "compound" (default) or "mean" (see face_discharge)
    conv : optional per-face conveyance tables from build_conv_tables. When given (only
        with the "subedge" rule, no path), each face's wetted area and conveyance come from
        a table lookup at the face level z = max(eta_L, eta_R) instead of re-summing the
        sub-edge depths. Reproduces the direct "subedge" result to the table's accuracy.
    advection : if True, add the convective acceleration d(qu)/dx to the face momentum
        balance (first-order upwind, ``_adv_term``), turning the plain local-inertial step
        into the full inertial step. Off by default (then the step is bit-identical to the
        local-inertial scheme). The term vanishes at rest and on near-dry faces.

    Experimental face fixes, all off by default (2026-12-05; bit-identical when off):
    thin_cap : > 0 caps every sub-edge depth on a downhill face at the upstream cell's
        mean wet depth while that depth is below thin_cap (m) (``thin_cap_depths``).
        Direct face path only (not conv tables, strip or path).
    thin_slope : with thin_cap, cap only faces whose mean-bed slope (fall / dx) is at
        least thin_slope; 0 = every downhill face.
    fric_seed : start a newly wet face's friction from the steady Manning flux
        (``_face_q_from_sums``).
    slope_gate : (S_lo, S_hi) scales the "slope" rule's drop by the bed-slope gate
        ``gate_weight(|zmean_L - zmean_R| / dx, S_lo, S_hi)``, so gentle faces fall
        back to "subedge" and steep faces keep the full drop. None = plain "slope".
    theta_min : > 0 turns on the adaptive upwind theta blend (``_face_q_from_sums``).
    """
    if conv is not None and (path or face_rule != "subedge"):
        raise ValueError("conv tables apply only to the 'subedge' rule with path=False")
    strip = face_rule.startswith("strip")
    if strip and conv is not None:
        raise ValueError("conv tables apply only to the 'subedge' rule")
    ny, nx = eta.shape
    zm = zmean(tables)
    dx = tables["dx"]
    dx_fine = tables["dx_fine"]
    faces_x = tables["faces_x"]
    faces_y = tables["faces_y"]
    dem_blocks = tables.get("dem_blocks")
    crest_x = tables.get("crest_x")
    crest_y = tables.get("crest_y")
    if strip:
        if dem_blocks is None:
            raise ValueError("the 'strip' face rules need the fine DEM blocks "
                             "(build_tables with the fine DEM)")
        r = int(tables["r"])
        nedge = faces_x.shape[-1]
        lin = face_rule == "strip_lin"

    qx_new = np.zeros_like(qx)
    qy_new = np.zeros_like(qy)

    cx = conv["x"] if conv is not None else None
    cy = conv["y"] if conv is not None else None
    hw = wet_depth(eta, tables) if thin_cap > 0.0 else None
    gate = slope_gate is not None and face_rule == "slope" and not path
    g_lo = g_hi = 0.0
    if gate:
        g_lo, g_hi = float(slope_gate[0]), float(slope_gate[1])
    fx = {"fric_seed": fric_seed, "theta_min": theta_min}

    # x-momentum
    for j in range(ny):
        for i in range(nx - 1):
            slope = (eta[j, i + 1] - eta[j, i]) / dx
            nf = _face_n(n, j, i, j, i + 1)
            qo = qx[j, i + 1]
            fx["q_nb"] = (qx[j, i] if qo >= 0.0 else qx[j, i + 2]) if theta_min > 0.0 else 0.0
            if strip:
                hk = strip_hk(faces_x[j, i + 1], dem_blocks[j, i], dem_blocks[j, i + 1],
                              r, 0, eta[j, i], eta[j, i + 1], lin)
                if hk is not None:
                    h_s, k_s = hk
                    adv = (_adv_term(qx[j, i + 1], qx[j, i], qx[j, i + 2], h_s, dx)
                           if advection else 0.0)
                    qx_new[j, i + 1] = _face_q_from_sums(
                        h_s * nedge, k_s * nedge, nedge, qx[j, i + 1], slope, nf,
                        dt, dx, dx_fine, friction, froude_max, adv, **fx)
                continue
            if cx is not None:
                z = eta[j, i] if eta[j, i] > eta[j, i + 1] else eta[j, i + 1]
                sd, s53, nw = _interp_face(cx["levels"][j, i + 1], cx["S_h"][j, i + 1],
                                           cx["S_h53"][j, i + 1], cx["N_wet"][j, i + 1], z)
                adv = (_adv_term(qx[j, i + 1], qx[j, i], qx[j, i + 2], sd * dx_fine / dx, dx)
                       if advection else 0.0)
                qx_new[j, i + 1] = _face_q_from_sums(sd, s53, nw, qx[j, i + 1], slope, nf,
                                                     dt, dx, dx_fine, friction, froude_max, adv,
                                                     **fx)
                continue
            if path and dem_blocks is not None:
                d = face_depths_traced(
                    eta[j, i], eta[j, i + 1], dem_blocks[j, i], dem_blocks[j, i + 1],
                    axis="x", crest=None if crest_x is None else crest_x[j, i + 1])
            else:
                ds = gate_weight(abs(zm[j, i] - zm[j, i + 1]) / dx, g_lo, g_hi) if gate else 1.0
                d = face_depths(eta[j, i], eta[j, i + 1], faces_x[j, i + 1], face_rule,
                                zm[j, i], zm[j, i + 1], drop_scale=ds)
                if hw is not None:
                    d = thin_cap_depths(d, eta[j, i], eta[j, i + 1], zm[j, i], zm[j, i + 1],
                                        hw[j, i], hw[j, i + 1], thin_cap, thin_slope * dx)
            adv = (_adv_term(qx[j, i + 1], qx[j, i], qx[j, i + 2],
                             float(np.sum(d)) * dx_fine / dx, dx) if advection else 0.0)
            qx_new[j, i + 1] = face_discharge(d, qx[j, i + 1], slope, nf,
                                              dt, dx, dx_fine, friction, froude_max, adv, **fx)

    # y-momentum
    for j in range(ny - 1):
        for i in range(nx):
            slope = (eta[j + 1, i] - eta[j, i]) / dx
            nf = _face_n(n, j, i, j + 1, i)
            qo = qy[j + 1, i]
            fx["q_nb"] = (qy[j, i] if qo >= 0.0 else qy[j + 2, i]) if theta_min > 0.0 else 0.0
            if strip:
                hk = strip_hk(faces_y[j + 1, i], dem_blocks[j, i], dem_blocks[j + 1, i],
                              r, 1, eta[j, i], eta[j + 1, i], lin)
                if hk is not None:
                    h_s, k_s = hk
                    adv = (_adv_term(qy[j + 1, i], qy[j, i], qy[j + 2, i], h_s, dx)
                           if advection else 0.0)
                    qy_new[j + 1, i] = _face_q_from_sums(
                        h_s * nedge, k_s * nedge, nedge, qy[j + 1, i], slope, nf,
                        dt, dx, dx_fine, friction, froude_max, adv, **fx)
                continue
            if cy is not None:
                z = eta[j, i] if eta[j, i] > eta[j + 1, i] else eta[j + 1, i]
                sd, s53, nw = _interp_face(cy["levels"][j + 1, i], cy["S_h"][j + 1, i],
                                           cy["S_h53"][j + 1, i], cy["N_wet"][j + 1, i], z)
                adv = (_adv_term(qy[j + 1, i], qy[j, i], qy[j + 2, i], sd * dx_fine / dx, dx)
                       if advection else 0.0)
                qy_new[j + 1, i] = _face_q_from_sums(sd, s53, nw, qy[j + 1, i], slope, nf,
                                                     dt, dx, dx_fine, friction, froude_max, adv,
                                                     **fx)
                continue
            if path and dem_blocks is not None:
                d = face_depths_traced(
                    eta[j, i], eta[j + 1, i], dem_blocks[j, i], dem_blocks[j + 1, i],
                    axis="y", crest=None if crest_y is None else crest_y[j + 1, i])
            else:
                ds = gate_weight(abs(zm[j, i] - zm[j + 1, i]) / dx, g_lo, g_hi) if gate else 1.0
                d = face_depths(eta[j, i], eta[j + 1, i], faces_y[j + 1, i], face_rule,
                                zm[j, i], zm[j + 1, i], drop_scale=ds)
                if hw is not None:
                    d = thin_cap_depths(d, eta[j, i], eta[j + 1, i], zm[j, i], zm[j + 1, i],
                                        hw[j, i], hw[j + 1, i], thin_cap, thin_slope * dx)
            adv = (_adv_term(qy[j + 1, i], qy[j, i], qy[j + 2, i],
                             float(np.sum(d)) * dx_fine / dx, dx) if advection else 0.0)
            qy_new[j + 1, i] = face_discharge(d, qy[j + 1, i], slope, nf,
                                              dt, dx, dx_fine, friction, froude_max, adv, **fx)

    limit_outflow(eta, qx_new, qy_new, tables, dt)

    # continuity via volume
    eta_new = eta.copy()
    for j in range(ny):
        for i in range(nx):
            qx_l = qx_new[j, i] if i > 0 else 0.0
            qx_r = qx_new[j, i + 1] if i < nx - 1 else 0.0
            qy_b = qy_new[j, i] if j > 0 else 0.0
            qy_t = qy_new[j + 1, i] if j < ny - 1 else 0.0
            dV = -dt * ((qx_r - qx_l) + (qy_t - qy_b)) * dx
            V_old = cell_volume_ij(eta[j, i], j, i, tables)
            V_new = max(V_old + dV, 0.0)
            eta_new[j, i] = invert_eta_ij(V_new, j, i, tables)
    return eta_new, qx_new, qy_new


def limit_outflow(eta, qx, qy, tables, dt):
    """Scale each cell's outgoing faces so it cannot send more water than it holds.

    Without this a draining cell went below zero volume and the clamp in the
    continuity update created water (several % of the volume on a dam break down
    a slope). Same rule as the core: a face takes the factor of its donor cell. Works
    in place on interior faces; boundary faces are 0 here.
    """
    ny, nx = eta.shape
    dx = float(tables["dx"])
    V = cell_volume(eta, tables)
    out = np.zeros((ny, nx))
    if nx > 1:
        f = qx[:, 1:-1]
        out[:, :-1] += np.maximum(f, 0.0)
        out[:, 1:] += np.maximum(-f, 0.0)
    if ny > 1:
        f = qy[1:-1, :]
        out[:-1, :] += np.maximum(f, 0.0)
        out[1:, :] += np.maximum(-f, 0.0)
    need = out * dt * dx
    fac = np.ones((ny, nx))
    np.divide(V, need, out=fac, where=need > V)
    if nx > 1:
        f = qx[:, 1:-1]
        qx[:, 1:-1] = f * np.where(f > 0.0, fac[:, :-1], fac[:, 1:])
    if ny > 1:
        f = qy[1:-1, :]
        qy[1:-1, :] = f * np.where(f > 0.0, fac[:-1, :], fac[1:, :])


H_DRY = 1e-3
H_VEL = 0.01
H_CAP = 10.0


def depth_from_eta(eta, tables):
    """Depth above the lowest sub-cell. On r=1 that is the DEM bed."""
    return np.maximum(np.asarray(eta, float) - tables["zbed"], 0.0)


def cell_speed(eta, qx, qy, tables, face_rule="slope"):
    """Faster-face speed, q / flow depth. Faces shallower than 1 cm are 0.

    Same publication rule as the core maxVc: a thin face cannot publish a large
    velocity, and a cell takes the faster of its two faces on each axis.
    """
    # the strip rules affect only the face momentum; the dt/speed estimate uses the
    # face-line sub-edge depths (subedge), as the compiled kernel's face_h does for its
    # non-strip part — a slightly conservative dt, never used for the published result
    if face_rule.startswith("strip"):
        face_rule = "subedge"
    eta = np.asarray(eta, float)
    dx = float(tables["dx"])
    dx_fine = float(tables["dx_fine"])
    ny, nx = eta.shape
    vx = np.zeros((ny, nx))
    vy = np.zeros((ny, nx))

    zb = zmean(tables)

    def _axis(el, er, zl, zr, faces, q):
        eta_f = np.maximum(el, er)
        if face_rule == "slope":
            eta_f = eta_f - face_drop(el, er, zl, zr)
        zmax = faces.max(axis=-1)
        blocked = (zmax >= el) & (zmax >= er) if face_rule == "sill" else False
        h = np.maximum(eta_f[..., None] - faces, 0.0).sum(axis=-1) * dx_fine / dx
        h = np.where(blocked, 0.0, h)
        hf = np.minimum(h, H_CAP)
        out = np.zeros(q.shape, dtype=np.float64)
        np.divide(np.abs(q), hf, out=out, where=h >= H_VEL)
        return out

    if nx > 1:
        v = _axis(eta[:, :-1], eta[:, 1:], zb[:, :-1], zb[:, 1:], tables["faces_x"][:, 1:-1, :],
                  qx[:, 1:-1])
        vx[:, :-1] = np.maximum(vx[:, :-1], v)
        vx[:, 1:] = np.maximum(vx[:, 1:], v)
    if ny > 1:
        v = _axis(eta[:-1, :], eta[1:, :], zb[:-1, :], zb[1:, :], tables["faces_y"][1:-1, :, :],
                  qy[1:-1, :])
        vy[:-1, :] = np.maximum(vy[:-1, :], v)
        vy[1:, :] = np.maximum(vy[1:, :], v)
    return np.hypot(vx, vy)


def storage_rate(eta, tables, face_rule="slope"):
    """Largest sqrt(g h_f / A_store) over the faces (1/s), for the gravity-wave step limit.

    Two cells joined by a face of flow depth h_f exchange water at a rate set by the face
    and by how much plan area each cell stores over. A full cell stores over dx^2, which
    gives the usual dx / sqrt(g h). A subgrid cell that is wet over only part of its plan
    (a channel in a wide cell) stores over less, so a level difference swings back faster
    and the explicit step must be shorter: dt <= cfl * sqrt(A_store / (g h_f)). A_store is
    the smaller of the two cells' wet plan areas at the face level max(eta_l, eta_r), so a
    dry cell being filled from a deep neighbour is judged by the area it is about to fill,
    not by its few wet pixels.
    """
    if face_rule.startswith("strip"):
        face_rule = "subedge"   # dt estimate only (see cell_speed)
    eta = np.asarray(eta, float)
    s = tables["s"]
    asub = float(tables["asub"])
    dx = float(tables["dx"])
    dx_fine = float(tables["dx_fine"])
    ny, nx = eta.shape
    best = 0.0

    zb = zmean(tables)

    def _axis(el, er, zl, zr, sl, sr, faces):
        eta_f = np.maximum(el, er)
        eta_h = eta_f - face_drop(el, er, zl, zr) if face_rule == "slope" else eta_f
        h = np.maximum(eta_h[..., None] - faces, 0.0).sum(axis=-1) * dx_fine / dx
        if face_rule == "sill":
            zmax = faces.max(axis=-1)
            h = np.where((zmax >= el) & (zmax >= er), 0.0, h)
        a_l = (sl < eta_f[..., None]).sum(axis=-1) * asub
        a_r = (sr < eta_f[..., None]).sum(axis=-1) * asub
        a = np.maximum(np.minimum(a_l, a_r), asub)
        r = np.sqrt(G * np.minimum(h, H_CAP) / a)
        r = np.where(h > H_DRY, r, 0.0)
        return float(r.max()) if r.size else 0.0

    if nx > 1:
        best = max(best, _axis(eta[:, :-1], eta[:, 1:], zb[:, :-1], zb[:, 1:], s[:, :-1], s[:, 1:],
                               tables["faces_x"][:, 1:-1, :]))
    if ny > 1:
        best = max(best, _axis(eta[:-1, :], eta[1:, :], zb[:-1, :], zb[1:, :], s[:-1, :], s[1:, :],
                               tables["faces_y"][1:-1, :, :]))
    return best


def _series_times(series):
    if hasattr(series, "times"):
        return np.asarray(series.times, float)
    return np.asarray(series[0], float)


def suggest_dt(eta, qx, qy, tables, cfl, dt_max, t, sources, face_rule="slope",
               signals=None):
    """Local-inertial step: cfl * dx / max(sqrt(gh), face speed), cfl / storage rate,
    and not past the next hydrograph ordinate. A dry grid uses dt_max.

    signals = (largest cell speed, largest storage rate[, largest depth]) for this state,
    when the caller already has them (the compiled kernels compute them in their passes).
    """
    if signals is not None and len(signals) > 2:
        hmax = float(signals[2])
    else:
        h = depth_from_eta(eta, tables)
        hmax = float(h.max()) if h.size else 0.0
    signal = (G * hmax) ** 0.5 if hmax > H_DRY else 0.0
    rate = 0.0
    if hmax > H_DRY:
        if signals is not None:
            vmax, rate = signals[0], signals[1]
            signal = max(signal, float(vmax))
        else:
            if qx is not None and qy is not None:
                signal = max(signal, float(cell_speed(eta, qx, qy, tables, face_rule).max()))
            rate = storage_rate(eta, tables, face_rule)
    dt = float(dt_max)
    dx = float(tables["dx"])
    if signal > 1e-9:
        dt = min(dt, float(cfl) * dx / signal)
    if rate > 1e-12:
        dt = min(dt, float(cfl) / rate)
    for item in sources or ():
        ts = _series_times(item[2])
        nxt = ts[ts > t + 1e-9]
        if nxt.size:
            dt = min(dt, float(nxt[0] - t))
    if not dt > 0.0:
        dt = min(float(dt_max), 1e-3)
    return dt


WALL_M = 1000.0


def wall_nodata(dem, nodata=-9999.0, valid=None):
    """(dem with every no-data cell raised to a wall, valid mask).

    A no-data cell must not take water. Left at -9999 it is a 10 km deep pit
    that the volume tables fill and the step chases. The wall is WALL_M above
    the highest valid cell, so no face into it ever opens.
    """
    dem = np.array(dem, dtype=np.float64, copy=True)
    ok = np.isfinite(dem) & ~np.isclose(dem, nodata, atol=1e-4)
    if valid is not None:
        ok &= np.asarray(valid, bool)
    if not ok.any():
        raise ValueError("the DEM has no valid cells")
    dem[~ok] = float(dem[ok].max()) + WALL_M
    return dem, ok


def free_edge_outflow(eta, qfree, tables, free, n, dt, face_rule="slope",
                      friction="compound", froude_max=0.0):
    """Drain the FREE edges. Returns the volume that left the grid (m3).

    The FREE edge of segais.core (method spec section 6): the previous edge
    discharge and the water-surface slope to the inner neighbour are both taken
    as outward, so the edge only ever drains, and a cell cannot lose more water
    than it holds. qfree holds each side's last discharge.

    The edge is the cell's own outer face, treated like an inner face: its
    sub-edge depths at the cell's level (face_rule) and the same friction
    (face_discharge). Before 2026-12-03 it used the cell's mean depth
    volume / dx^2, which under-drained a channel that fills part of a wide cell
    and backed water up from the outlet.
    """
    if not free:
        return 0.0
    eta = np.asarray(eta)
    ny, nx = eta.shape
    dx = float(tables["dx"])
    dx_fine = float(tables["dx_fine"])
    zbed = tables["zbed"]
    fx, fy = tables["faces_x"], tables["faces_y"]
    n_field = np.broadcast_to(np.asarray(n, float), (ny, nx))
    out = 0.0
    for side in sorted(free):
        if side == "E":
            cells = [(j, nx - 1) for j in range(ny)]
            inner = [(j, nx - 2) if nx >= 2 else None for j in range(ny)]
            edge = [fx[j, nx] for j in range(ny)]
        elif side == "W":
            cells = [(j, 0) for j in range(ny)]
            inner = [(j, 1) if nx >= 2 else None for j in range(ny)]
            edge = [fx[j, 0] for j in range(ny)]
        elif side == "S":
            cells = [(ny - 1, i) for i in range(nx)]
            inner = [(ny - 2, i) if ny >= 2 else None for i in range(nx)]
            edge = [fy[ny, i] for i in range(nx)]
        elif side == "N":
            cells = [(0, i) for i in range(nx)]
            inner = [(1, i) if ny >= 2 else None for i in range(nx)]
            edge = [fy[0, i] for i in range(nx)]
        else:
            continue
        q_prev = qfree.get(side)
        if q_prev is None:
            q_prev = np.zeros(len(cells))
        q_now = np.zeros(len(cells))
        # a cell holds water only while its level is above its lowest sub-cell, so the
        # dry edge cells (most of them, most of the time) are skipped with one array test
        jj = np.fromiter((c[0] for c in cells), int, len(cells))
        ii = np.fromiter((c[1] for c in cells), int, len(cells))
        for k in np.flatnonzero(eta[jj, ii] > zbed[jj, ii]):
            (j, i), nb, faces = cells[k], inner[k], edge[k]
            V = cell_volume_ij(float(eta[j, i]), j, i, tables)
            if not V > 0.0:
                continue
            e_c = float(eta[j, i])
            # the strip rules need a neighbour box between cell centres; an outer (free)
            # face has none, so it falls back to the sub-edge depths on the face line
            edge_rule = "subedge" if face_rule.startswith("strip") else face_rule
            d = face_depths(e_c, e_c, faces, edge_rule)
            e_in = float(eta[nb]) if nb is not None else float(zbed[j, i])
            q0 = abs(float(q_prev[k]))
            q = face_discharge(d, q0, -abs(e_c - e_in) / dx, float(n_field[j, i]), dt, dx,
                               dx_fine, friction, froude_max)
            if not q > 0.0:
                continue
            dV = min(q * dt * dx, V)
            eta[j, i] = invert_eta_ij(V - dV, j, i, tables)
            q_now[k] = dV / (dt * dx)
            out += dV
        qfree[side] = q_now
    return out
