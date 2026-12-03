"""Channel beds below the surveyed water surface.

Airborne lidar returns the water surface, not the bed, so a volume or conveyance table
built from it leaves out the whole wetted channel. Two estimators are provided, both for a
rectangular channel, the shape assumed by Neal et al. (2026):

- `bed_uniform`: depth from Manning's equation with the water-surface slope standing in for
  the friction slope (uniform flow). This is the first guess in Neal et al. (2026) and is
  enough when only one water surface is known, such as the survey-day surface in a lidar
  DEM.
- `fit_bed`: the method of Neal et al. (2026). Bed levels at a few knots are adjusted until
  a steady one-dimensional profile, d(eta)/dx = -Sf (the local-inertia steady state),
  matches one or more observed water-surface profiles. The misfit is their "Tulip"
  function, quadratic for small errors and logarithmic for large ones, so bad observations
  and unmodelled weirs do not drag the bed. A smoothness term keeps the bed plausible.
  Knots should be no closer than about half a backwater length, or the fit follows noise.

The estimate is tied to the discharge it was made with. `burn_bed` then lowers the fine
DEM inside the water mask; it never raises ground.
"""
from __future__ import annotations

from collections import deque

import numpy as np

G = 9.81
_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _radius(h, w):
    return w * h / (w + 2.0 * h)


def manning_depth(q_total, width, slope, n):
    """Uniform-flow depth of a rectangular channel (m). Arguments broadcast."""
    q_total, width, slope, n = np.broadcast_arrays(*(np.asarray(a, float)
                                                     for a in (q_total, width, slope, n)))
    if np.any(width <= 0) or np.any(slope <= 0) or np.any(n <= 0) or np.any(q_total < 0):
        raise ValueError("width, slope and n must be positive and discharge non-negative")
    lo = np.zeros(q_total.shape)
    hi = np.ones(q_total.shape)

    def flow(h):
        return width * h * _radius(h, width) ** (2.0 / 3.0) * np.sqrt(slope) / n

    for _ in range(60):                       # grow the bracket
        short = flow(hi) < q_total
        if not short.any():
            break
        hi = np.where(short, hi * 2.0, hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        low = flow(mid) < q_total
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    return 0.5 * (lo + hi)


def friction_slope(q_total, width, h, n):
    """Sf = n^2 (q/h)^2 R^(-4/3), q = Q / width (Neal et al., 2026, Sec. 2.2.1)."""
    h = np.maximum(h, 1e-3)
    return (n * q_total / (width * h)) ** 2 * _radius(h, width) ** (-4.0 / 3.0)


def surface_slope(x, wse, window: int = 5, floor: float = 1e-5):
    """Downstream water-surface slope (positive), never below `floor`.

    The slope at each node is the least-squares line through the nodes within `window`
    on either side (fewer at the ends). x is chainage increasing downstream.
    """
    x = np.asarray(x, float)
    wse = np.asarray(wse, float)
    n = len(x)
    k = max(1, int(window))
    lo = np.maximum(np.arange(n) - k, 0)
    hi = np.minimum(np.arange(n) + k + 1, n)

    def wsum(a):
        c = np.concatenate([[0.0], np.cumsum(a)])
        return c[hi] - c[lo]

    xr = x - x.mean()                         # centred, to keep the sums well conditioned
    cnt = (hi - lo).astype(float)
    sx, sy, sxx, sxy = wsum(xr), wsum(wse), wsum(xr * xr), wsum(xr * wse)
    den = cnt * sxx - sx * sx
    slope = np.where(den > 0, (cnt * sxy - sx * sy) / np.where(den > 0, den, 1.0), 0.0)
    return np.maximum(-slope, floor)


def bed_uniform(x, wse, q_total, width, n, window: int = 5, slope_floor: float = 1e-5):
    """Bed level = water surface - uniform-flow depth, with the smoothed surface slope."""
    s = surface_slope(x, wse, window, slope_floor)
    return np.asarray(wse, float) - manning_depth(q_total, width, s, n)


def steady_profile(x, bed, q_total, width, n, eta_down):
    """Water surface for steady flow with d(eta)/dx = -Sf, integrated upstream.

    x: chainage increasing downstream (m,). bed, width: (m,). q_total, eta_down: scalars or
    (k,) arrays, one per flow. Returns eta with shape (k, m) (or (m,) for scalar input).
    Each step is solved with the friction slope averaged over the reach (a few fixed-point
    passes), and the depth is kept above 1 cm.
    """
    x = np.asarray(x, float)
    bed = np.asarray(bed, float)
    width = np.broadcast_to(np.asarray(width, float), x.shape)
    scalar = np.ndim(q_total) == 0 and np.ndim(eta_down) == 0
    q = np.atleast_1d(np.asarray(q_total, float))
    ed = np.broadcast_to(np.atleast_1d(np.asarray(eta_down, float)), q.shape)
    m = len(x)
    eta = np.empty((len(q), m))
    eta[:, -1] = np.maximum(ed, bed[-1] + 0.01)
    for k in range(m - 2, -1, -1):
        dxk = x[k + 1] - x[k]
        sf1 = friction_slope(q, width[k + 1], eta[:, k + 1] - bed[k + 1], n)
        e = eta[:, k + 1] + sf1 * dxk
        for _ in range(4):
            sf0 = friction_slope(q, width[k], np.maximum(e - bed[k], 0.01), n)
            e = eta[:, k + 1] + 0.5 * (sf0 + sf1) * dxk
        eta[:, k] = np.maximum(e, bed[k] + 0.01)
    return eta[0] if scalar else eta


def tulip(e, sigma: float = 1.0):
    """Tulip misfit of Neal et al. (2026): u for u <= 1, else log(u) + 1, u = (e/sigma)^2."""
    u = (np.asarray(e, float) / sigma) ** 2
    return np.where(u <= 1.0, u, np.log(np.maximum(u, 1.0)) + 1.0)


def fit_bed(x, wse_obs, q_total, width, n, knots: int = 8, obs_sigma=0.15,
            smooth: float = 1.0, misfit: str = "tulip", max_sweeps: int = 200,
            first_step: float = 0.5, last_step: float = 0.01):
    """Bed levels that reproduce observed water surfaces (Neal et al., 2026).

    x        : (m,) chainage increasing downstream
    wse_obs  : (k, m) observed water-surface levels, NaN where there is none
    q_total  : (k,) discharge at each observation
    width    : scalar or (m,) channel width
    obs_sigma: scalar or (k, m) observation error (m)
    knots    : number of equally spaced bed points; the bed is linear between them
    smooth   : weight of the squared second difference of the knot levels (per m^2)

    The downstream level of each simulated profile is the uniform-flow depth on the mean
    observed surface slope, so no downstream observation is required. The search is a
    coordinate search with a halving step; it needs no derivatives, which suits the Tulip
    function. Returns (bed (m,), info).
    """
    if misfit not in ("tulip", "quadratic"):
        raise ValueError('misfit must be "tulip" or "quadratic"')
    x = np.asarray(x, float)
    obs = np.atleast_2d(np.asarray(wse_obs, float))
    q = np.atleast_1d(np.asarray(q_total, float))
    if obs.shape != (len(q), len(x)):
        raise ValueError("wse_obs must have one row per discharge and one column per node")
    width = np.broadcast_to(np.asarray(width, float), x.shape)
    sig = np.broadcast_to(np.asarray(obs_sigma, float), obs.shape)
    have = np.isfinite(obs)
    if not have.any():
        raise ValueError("no observed water levels")
    xk = np.linspace(x[0], x[-1], int(knots))
    mean_wse = np.array([np.nanmean(obs[:, i]) if have[:, i].any() else np.nan
                         for i in range(len(x))])
    ok = np.isfinite(mean_wse)
    mean_wse = np.interp(x, x[ok], mean_wse[ok])
    s_mean = max((mean_wse[0] - mean_wse[-1]) / (x[-1] - x[0]), 1e-5)
    w_down = float(width[-1])

    def cost(zk):
        bed = np.interp(x, xk, zk)
        h_down = manning_depth(q, w_down, s_mean, n)
        eta = steady_profile(x, bed, q, width, n, bed[-1] + h_down)
        e = np.where(have, (obs - eta) / sig, 0.0)
        d = tulip(e) if misfit == "tulip" else e * e
        fit = float(np.where(have, d, 0.0).sum() / have.sum())
        rough = float(np.sum(np.diff(zk, 2) ** 2)) if len(zk) > 2 else 0.0
        return fit + smooth * rough / max(len(zk) - 2, 1), fit

    q_ref = float(np.median(q))
    zk = np.interp(xk, x, mean_wse - manning_depth(q_ref, width, surface_slope(x, mean_wse), n))
    best, fit = cost(zk)
    first = fit
    step, sweeps = float(first_step), 0
    while step >= last_step and sweeps < max_sweeps:
        sweeps += 1
        moved = False
        for a in range(len(zk)):
            for sgn in (1.0, -1.0):
                trial = zk.copy()
                trial[a] += sgn * step
                c, f = cost(trial)
                if c < best - 1e-12:
                    zk, best, fit, moved = trial, c, f, True
                    break
        if not moved:
            step *= 0.5
    bed = np.interp(x, xk, zk)
    return bed, {"knots_x": xk, "knots_z": zk, "misfit": fit, "first_guess_misfit": first,
                 "cost": best, "sweeps": sweeps, "knot_spacing_m": float(xk[1] - xk[0])}


def flat_water(z: np.ndarray, dx: float, min_area: float = 400.0, tol: float = 0.005):
    """Mask of hydro-flattened water: flat patches of at least `min_area` m2.

    Two neighbouring pixels are level when they differ by less than `tol`. A pixel level
    with at least three of its four neighbours is water-like; patches of such pixels that
    reach `min_area` are kept, together with the pixels level with them (the corners along
    the bank). Lidar DEMs are flattened bank to bank over water, so this finds lakes and
    channels without a separate water layer.
    """
    from .sinks import label_regions
    zz = np.asarray(z, float)
    ny, nx = zz.shape
    with np.errstate(invalid="ignore"):
        lr = np.abs(zz[:, 1:] - zz[:, :-1]) < tol          # level with the pixel to the east
        ud = np.abs(zz[1:, :] - zz[:-1, :]) < tol          # level with the pixel to the south
    cnt = np.zeros((ny, nx), np.int8)
    cnt[:, :-1] += lr
    cnt[:, 1:] += lr
    cnt[:-1, :] += ud
    cnt[1:, :] += ud
    lab, n = label_regions(cnt >= 3, 4)
    area = np.bincount(lab.ravel(), minlength=n + 1) * dx * dx
    keep = area >= min_area
    keep[0] = False
    core = keep[lab]
    out = core.copy()
    out[:, :-1] |= lr & core[:, 1:]
    out[:, 1:] |= lr & core[:, :-1]
    out[:-1, :] |= ud & core[1:, :]
    out[1:, :] |= ud & core[:-1, :]
    return out


def assign_stations(water: np.ndarray, chain: np.ndarray) -> np.ndarray:
    """For each water pixel, the index of the chain pixel it reaches first through water.

    -1 where the pixel is dry or its water patch does not touch the chain.
    """
    water = np.asarray(water, bool)
    ny, nx = water.shape
    wl = water.tolist()
    st = [[-1] * nx for _ in range(ny)]
    todo: deque = deque()
    for k, (j, i) in enumerate(np.asarray(chain, np.int64)):
        j, i = int(j), int(i)
        if 0 <= j < ny and 0 <= i < nx and wl[j][i] and st[j][i] < 0:
            st[j][i] = k
            todo.append((j, i))
    while todo:
        j, i = todo.popleft()
        for dj, di in _N4:
            a, b = j + dj, i + di
            if 0 <= a < ny and 0 <= b < nx and wl[a][b] and st[a][b] < 0:
                st[a][b] = st[j][i]
                todo.append((a, b))
    return np.array(st, np.int64)


def channel_width(station: np.ndarray, n_chain: int, dx: float, window: int = 25):
    """Width along the chain from the water mask: pixels per station x dx, smoothed.

    Stations with no water get the width of their neighbours.
    """
    cnt = np.bincount(station[station >= 0], minlength=n_chain).astype(float)
    k = max(1, int(window))
    pad = np.pad(cnt, k, mode="edge")
    w = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid") * dx
    return np.maximum(w, dx)


def burn_bed(z: np.ndarray, water: np.ndarray, chain: np.ndarray, bed_along: np.ndarray,
             taper_px: int = 0):
    """Lower the fine DEM inside a water mask to a bed profile given along a pixel chain.

    Each water pixel takes the bed level of the chain pixel it is connected to by the
    shortest path through water. With `taper_px` > 0 the cut grows linearly from the bank
    over that many pixels, giving sloped banks; 0 gives a rectangular section. Water
    patches the chain does not touch are left alone. Ground is never raised.

    Returns (z_new, record).
    """
    z = np.asarray(z, float)
    water = np.asarray(water, bool)
    chain = np.asarray(chain, np.int64)
    bed_along = np.asarray(bed_along, float)
    if len(bed_along) != len(chain):
        raise ValueError("bed_along needs one level per chain pixel")
    station = assign_stations(water, chain)
    hit = station >= 0
    target = np.where(hit, bed_along[np.maximum(station, 0)], np.inf)
    if taper_px > 0:
        # steps from the bank, by peeling the mask
        dist = np.zeros(z.shape, np.int64)
        inner = hit.copy()
        for d in range(1, int(taper_px) + 1):
            dist[inner] = d
            e = inner.copy()
            e[1:, :] &= inner[:-1, :]
            e[:-1, :] &= inner[1:, :]
            e[:, 1:] &= inner[:, :-1]
            e[:, :-1] &= inner[:, 1:]
            e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = False
            inner = e
        dist[inner] = int(taper_px) + 1
        frac = np.clip(dist / float(taper_px + 1), 0.0, 1.0)
        target = np.where(hit, z - frac * np.maximum(z - target, 0.0), np.inf)
    new = np.where(hit, np.minimum(z, target), z)
    cut = z - new
    rec = {"water_pixels": int(hit.sum()), "cut_pixels": int((cut > 0).sum()),
           "max_cut_m": float(cut.max()) if cut.size else 0.0,
           "mean_cut_m": float(cut[hit].mean()) if hit.any() else 0.0,
           "status": "cut" if (cut > 0).any() else "unchanged"}
    return new, rec
