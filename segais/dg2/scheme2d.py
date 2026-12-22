"""NumPy reference of the slope-decoupled 2D RKDG2 shallow-water core.

Follows tools/rkdg2_spec.md (Kesserwani, Ayog & Bau 2018 [K18]; Shaw et al. 2021
[LF21]; Kesserwani & Liang 2012 [KL12]). State is cell-centred and modal: three
coefficients per conserved variable on the reference cell (xi, eta) in [-1,1]^2,

    U(x,y) | cell = U0 + xi * U1x + eta * U1y ,   xi = 2(x-xc)/dx, eta = 2(y-yc)/dy

for U in {h, qx=h u, qy=h v}. The bed z is a piecewise-planar, node-continuous DG2
field (z0, z1x, z1y). Reflective (closed) walls on all four sides.

The scheme is slope-decoupled: the x-slope residual uses only x-slopes (east/west
Riemann fluxes + the two x-centreline Gauss points), the y-slope only y-slopes
[K18 Eqs. 32-34, 40-42]. Lake-at-rest is preserved exactly by the decoupled
bed-slope sources [K18 Eqs. 85-86]: at rest h1x = -z1x and the x-slope flux
imbalance -(2 g z1x^2/dx) is cancelled by S1x = -(2 g z1x/dx) h1x.
"""
import numpy as np

G = 9.81
TOL_HDRY = 1e-4          # cell dry threshold (m) [K18]
TOL_FACE = 1e-8          # face velocity/dry threshold (m) [KL12]
CFL = 0.3                # DG2 Courant number (origin 1/(2p+1)=1/3; also <=0.5 positivity) [CS01]
INV_SQRT3 = 1.0 / np.sqrt(3.0)
M_THR = 10.0             # Krivodonova shock-detector threshold [LF21]


class Bed:
    """Piecewise-planar node-continuous bed modes, built from cell-centre DEM z."""

    def __init__(self, z_cell, dx):
        z = np.asarray(z_cell, dtype=np.float64)
        self.dx = float(dx)
        ny, nx = z.shape
        # Corner (grid-node) values via a 2x2 box average of the edge-padded cells,
        # Zc[i,j] is the corner shared by cells (i-1,j-1),(i-1,j),(i,j-1),(i,j), shape
        # (ny+1, nx+1). Face-centre node values come from the two corners of that edge,
        # so z0 = 1/2(zE+zW) = 1/2(zN+zS) holds and the bed is node-continuous in both
        # directions -- the condition the C-property proof needs [K18 Eqs. 79-82].
        zp = np.pad(z, 1, mode="edge")
        Zc = 0.25 * (zp[:-1, :-1] + zp[:-1, 1:] + zp[1:, :-1] + zp[1:, 1:])
        zW = 0.5 * (Zc[:-1, :-1] + Zc[1:, :-1])         # west edge (two west corners)
        zE = 0.5 * (Zc[:-1, 1:] + Zc[1:, 1:])           # east edge
        zN = 0.5 * (Zc[:-1, :-1] + Zc[:-1, 1:])         # north edge (lower row)
        zS = 0.5 * (Zc[1:, :-1] + Zc[1:, 1:])           # south edge (higher row)
        self.z0 = 0.5 * (zE + zW)                       # == 0.5*(zN+zS)
        self.z1x = 0.5 * (zE - zW)
        self.z1y = 0.5 * (zS - zN)                      # +y-slope toward higher row
        self.z = z


class DG2State:
    """Nine modal arrays (ny, nx): the SWE conserved variables and their x/y slopes."""

    NAMES = ("h0", "h1x", "h1y", "qx0", "qx1x", "qx1y", "qy0", "qy1x", "qy1y")

    def __init__(self, shape):
        for n in self.NAMES:
            setattr(self, n, np.zeros(shape))

    def copy(self):
        s = DG2State(self.h0.shape)
        for n in self.NAMES:
            setattr(s, n, getattr(self, n).copy())
        return s

    def axpy(self, a, other):
        """self <- self + a*other (all modes)."""
        for n in self.NAMES:
            setattr(self, n, getattr(self, n) + a * getattr(other, n))
        return self


def _shift(a, dr, dc):
    """Neighbour gather: out[i, j] = a[i+dr, j+dc], with the exposed domain edge
    replicated (edge-clamped index). Used only via the _E/_W/_N/_S helpers."""
    ny, nx = a.shape
    rows = np.clip(np.arange(ny) + dr, 0, ny - 1)
    cols = np.clip(np.arange(nx) + dc, 0, nx - 1)
    return a[np.ix_(rows, cols)]


def _E(a):   # east neighbour: out[i,j] = a[i, j+1]
    return _shift(a, 0, +1)


def _W(a):   # west neighbour: out[i,j] = a[i, j-1]
    return _shift(a, 0, -1)


def _S(a):   # south neighbour (higher row): out[i,j] = a[i+1, j]
    return _shift(a, +1, 0)


def _N(a):   # north neighbour (lower row): out[i,j] = a[i-1, j]
    return _shift(a, -1, 0)


def _vel(h, q):
    """Desingularised velocity q/h, zero in (near-)dry water. Uses TOL_HDRY, not the
    tiny TOL_FACE, so a thin leading film (1e-8..1e-4 m) can't produce a huge velocity
    that the CFL (which also keys on TOL_HDRY) would miss -- the classic dry-bed blow-up."""
    ok = h > TOL_HDRY
    return np.where(ok, q / np.where(ok, h, 1.0), 0.0)


def _hll_normal(hL, qnL, qtL, hR, qnR, qtR):
    """HLL flux for the 1D normal Riemann problem (normal discharge qn, transverse qt).
    Returns (Fh, Fqn, Fqt). Dry-aware wave speeds [KL12 Eqs. 22-25]."""
    hL = np.maximum(hL, 0.0); hR = np.maximum(hR, 0.0)
    uL = _vel(hL, qnL); uR = _vel(hR, qnR)
    cL = np.sqrt(G * hL); cR = np.sqrt(G * hR)
    dryL = hL <= TOL_FACE; dryR = hR <= TOL_FACE
    ustar = 0.5 * (uL + uR) + cL - cR
    cstar = 0.5 * (cL + cR) + 0.25 * (uL - uR)
    SL = np.where(dryL, uR - 2.0 * cR, np.minimum(uL - cL, ustar - cstar))
    SR = np.where(dryR, uL + 2.0 * cL, np.maximum(uR + cR, ustar + cstar))
    # physical normal fluxes: [qn, qn*u + 0.5 g h^2, qt*u]
    FhL = qnL; FhR = qnR
    FnL = qnL * uL + 0.5 * G * hL * hL; FnR = qnR * uR + 0.5 * G * hR * hR
    FtL = qtL * uL; FtR = qtR * uR
    denom = np.where(SR - SL == 0.0, 1.0, SR - SL)
    def pick(FL, FR, UL, UR):
        mid = (SR * FL - SL * FR + SL * SR * (UR - UL)) / denom
        return np.where(SL >= 0.0, FL, np.where(SR <= 0.0, FR, mid))
    Fh = pick(FhL, FhR, hL, hR)
    Fn = pick(FnL, FnR, qnL, qnR)
    Ft = pick(FtL, FtR, qtL, qtR)
    # both dry: no flux
    both = dryL & dryR
    Fh = np.where(both, 0.0, Fh); Fn = np.where(both, 0.0, Fn); Ft = np.where(both, 0.0, Ft)
    return Fh, Fn, Ft


def _recon_face(hIn, qnIn, qtIn, zIn, hOut, qnOut, qtOut, zOut):
    """Hydrostatic (depth-positivity) reconstruction at a shared face node [K18 Eqs. 55-57].
    In = inside/left limit, Out = neighbour/right limit, each already evaluated at the node."""
    zface = np.maximum(zIn, zOut)
    etaIn = hIn + zIn; etaOut = hOut + zOut
    hsIn = np.maximum(0.0, etaIn - zface)
    hsOut = np.maximum(0.0, etaOut - zface)
    uIn = _vel(hIn, qnIn); utIn = _vel(hIn, qtIn)
    uOut = _vel(hOut, qnOut); utOut = _vel(hOut, qtOut)
    return (hsIn, hsIn * uIn, hsIn * utIn, hsOut, hsOut * uOut, hsOut * utOut)


def _phys_x(h, qx, qy):
    u = _vel(h, qx)
    return qx, qx * u + 0.5 * G * h * h, qy * u


def _phys_y(h, qx, qy):
    v = _vel(h, qy)
    return qy, qx * v, qy * v + 0.5 * G * h * h


def _wellbalanced_slopes(U):
    """K18 mode re-definition for wet/dry (Eqs. 91-94). Rebuild the six slope modes from
    the depth-positive (clamped) face-node values, keeping the cell means, and zero the
    nodal discharge where its node is dry. On a fully wet cell every clamp is inactive, so
    this is the identity and the machine-exact smooth well-balancing is untouched; on a
    partially-dry cell it gives the flux, Gauss and source terms one consistent, non-
    negative planar state, which is what the C-property proof needs there."""
    W = U.copy()

    def rebuild_depth(h1):
        # clamp the two face-node depths >= 0 and rebuild the depth slope
        hp = np.maximum(U.h0 + h1, 0.0); hm = np.maximum(U.h0 - h1, 0.0)
        return 0.5 * (hp - hm)
    W.h1x = rebuild_depth(U.h1x)
    W.h1y = rebuild_depth(U.h1y)
    return W


def _assemble_faces(U, bed):
    """The six Riemann face-flux arrays (x: (ny,nx+1); y: (ny+1,nx)) for an already
    wet/dry-redefined state U, with reflective walls. Factored out of operator() so the
    local-timestepping coupling can freeze and override individual interface faces. Pure
    extraction -- byte-identical to the face block operator() used to contain."""
    ny, nx = U.h0.shape
    z0, z1x, z1y = bed.z0, bed.z1x, bed.z1y
    # ---- x faces: build Riemann fluxes at nx+1 faces (axis 1) --------------------------
    # east limit of each cell (contributes to its east/right face) and west limit
    hE = U.h0 + U.h1x; qxE = U.qx0 + U.qx1x; qyE = U.qy0 + U.qy1x; zEnode = z0 + z1x
    hW = U.h0 - U.h1x; qxW = U.qx0 - U.qx1x; qyW = U.qy0 - U.qy1x; zWnode = z0 - z1x
    # interior faces i=1..nx-1: left cell = col i-1 east limit, right = col i west limit
    hL = hE[:, :-1]; qnL = qxE[:, :-1]; qtL = qyE[:, :-1]; zL = zEnode[:, :-1]
    hR = hW[:, 1:]; qnR = qxW[:, 1:]; qtR = qyW[:, 1:]; zR = zWnode[:, 1:]
    rL = _recon_face(hL, qnL, qtL, zL, hR, qnR, qtR, zR)
    Fh_i, Fn_i, Ft_i = _hll_normal(*rL)
    Fx_h = np.zeros((ny, nx + 1)); Fx_qx = np.zeros((ny, nx + 1)); Fx_qy = np.zeros((ny, nx + 1))
    Fx_h[:, 1:-1] = Fh_i; Fx_qx[:, 1:-1] = Fn_i; Fx_qy[:, 1:-1] = Ft_i
    # reflective walls: mass/transverse 0, normal momentum = 0.5 g h_edge^2
    hWall_w = np.maximum(hW[:, 0], 0.0); hWall_e = np.maximum(hE[:, -1], 0.0)
    Fx_qx[:, 0] = 0.5 * G * hWall_w * hWall_w
    Fx_qx[:, -1] = 0.5 * G * hWall_e * hWall_e

    # ---- y faces: ny+1 faces (axis 0). +y-slope toward higher row index ----------------
    hS = U.h0 + U.h1y; qxS = U.qx0 + U.qx1y; qyS = U.qy0 + U.qy1y; zSnode = z0 + z1y
    hN = U.h0 - U.h1y; qxN = U.qx0 - U.qx1y; qyN = U.qy0 - U.qy1y; zNnode = z0 - z1y
    # interior faces j=1..ny-1: low-row cell (j-1) high limit, high-row cell (j) low limit
    hLy = hS[:-1, :]; qnLy = qyS[:-1, :]; qtLy = qxS[:-1, :]; zLy = zSnode[:-1, :]
    hRy = hN[1:, :]; qnRy = qyN[1:, :]; qtRy = qxN[1:, :]; zRy = zNnode[1:, :]
    rLy = _recon_face(hLy, qnLy, qtLy, zLy, hRy, qnRy, qtRy, zRy)
    Gh_i, Gn_i, Gt_i = _hll_normal(*rLy)   # Gn = y-momentum, Gt = x-momentum (transverse)
    Fy_h = np.zeros((ny + 1, nx)); Fy_qy = np.zeros((ny + 1, nx)); Fy_qx = np.zeros((ny + 1, nx))
    Fy_h[1:-1, :] = Gh_i; Fy_qy[1:-1, :] = Gn_i; Fy_qx[1:-1, :] = Gt_i
    hWall_n = np.maximum(hN[0, :], 0.0); hWall_s = np.maximum(hS[-1, :], 0.0)
    Fy_qy[0, :] = 0.5 * G * hWall_n * hWall_n
    Fy_qy[-1, :] = 0.5 * G * hWall_s * hWall_s
    return Fx_h, Fx_qx, Fx_qy, Fy_h, Fy_qy, Fy_qx


def operator(U, bed):
    """Slope-decoupled residuals (dU0/dt, dU1x/dt, dU1y/dt) for all three variables.
    Returns a DG2State holding the nine mode residuals. Reflective walls."""
    return operator_inject(U, bed)


def operator_inject(U, bed, Phi=None, ifx=None, ify=None):
    """operator(), but with the six Riemann face-flux arrays optionally overridden by the
    frozen values in Phi at the interface faces (ifx on x-faces, ify on y-faces). With
    Phi=None this is exactly operator() -- same operations in the same order, so the C++
    kernel's bit-parity with the NumPy build is preserved. The LTS driver injects a frozen
    interface flux so a coarse cell and its sub-cycling fine neighbour exchange the one
    identical face value (conservative, and zero at rest so well-balancing is untouched)."""
    dx = bed.dx
    ny, nx = U.h0.shape
    z1x, z1y = bed.z1x, bed.z1y
    U = _wellbalanced_slopes(U)         # wet/dry mode re-definition (identity if all wet)
    L = DG2State((ny, nx))
    Fx_h, Fx_qx, Fx_qy, Fy_h, Fy_qy, Fy_qx = _assemble_faces(U, bed)
    if Phi is not None:
        Fx_h = np.where(ifx, Phi["Fx_h"], Fx_h)
        Fx_qx = np.where(ifx, Phi["Fx_qx"], Fx_qx)
        Fx_qy = np.where(ifx, Phi["Fx_qy"], Fx_qy)
        Fy_h = np.where(ify, Phi["Fy_h"], Fy_h)
        Fy_qy = np.where(ify, Phi["Fy_qy"], Fy_qy)
        Fy_qx = np.where(ify, Phi["Fy_qx"], Fy_qx)

    # ---- centreline Gauss physical fluxes for the slope residuals ----------------------
    def gauss_x(sign):
        h = U.h0 + sign * U.h1x * INV_SQRT3
        qx = U.qx0 + sign * U.qx1x * INV_SQRT3
        qy = U.qy0 + sign * U.qy1x * INV_SQRT3
        return _phys_x(np.maximum(h, 0.0), qx, qy)
    gx1 = gauss_x(-1.0); gx2 = gauss_x(+1.0)
    FGx_h = gx1[0] + gx2[0]; FGx_qx = gx1[1] + gx2[1]; FGx_qy = gx1[2] + gx2[2]

    def gauss_y(sign):
        h = U.h0 + sign * U.h1y * INV_SQRT3
        qx = U.qx0 + sign * U.qx1y * INV_SQRT3
        qy = U.qy0 + sign * U.qy1y * INV_SQRT3
        return _phys_y(np.maximum(h, 0.0), qx, qy)
    gy1 = gauss_y(-1.0); gy2 = gauss_y(+1.0)
    GGy_h = gy1[0] + gy2[0]; GGy_qx = gy1[1] + gy2[1]; GGy_qy = gy1[2] + gy2[2]

    # ---- face flux differences per cell ------------------------------------------------
    FE_h = Fx_h[:, 1:]; FW_h = Fx_h[:, :-1]
    FE_qx = Fx_qx[:, 1:]; FW_qx = Fx_qx[:, :-1]
    FE_qy = Fx_qy[:, 1:]; FW_qy = Fx_qy[:, :-1]
    GN_h = Fy_h[1:, :]; GS_h = Fy_h[:-1, :]      # GN = high-row face (+slope), GS = low-row
    GN_qy = Fy_qy[1:, :]; GS_qy = Fy_qy[:-1, :]
    GN_qx = Fy_qx[1:, :]; GS_qx = Fy_qx[:-1, :]

    # ---- bed-slope sources (decoupled, [K18 Eqs. 85-86]) -------------------------------
    S0_qx = -G * U.h0 * (2.0 * z1x / dx)
    S0_qy = -G * U.h0 * (2.0 * z1y / dx)
    S1x_qx = -(2.0 * G * z1x / dx) * U.h1x
    S1y_qy = -(2.0 * G * z1y / dx) * U.h1y

    # ---- assemble (mass matrix inverse already folded in: slopes carry the factor 3) ---
    L.h0 = -(FE_h - FW_h) / dx - (GN_h - GS_h) / dx
    L.qx0 = -(FE_qx - FW_qx) / dx - (GN_qx - GS_qx) / dx + S0_qx
    L.qy0 = -(FE_qy - FW_qy) / dx - (GN_qy - GS_qy) / dx + S0_qy
    L.h1x = -(3.0 / dx) * (FE_h + FW_h - FGx_h)
    L.qx1x = -(3.0 / dx) * (FE_qx + FW_qx - FGx_qx) + S1x_qx
    L.qy1x = -(3.0 / dx) * (FE_qy + FW_qy - FGx_qy)
    L.h1y = -(3.0 / dx) * (GN_h + GS_h - GGy_h)
    L.qx1y = -(3.0 / dx) * (GN_qx + GS_qx - GGy_qx)
    L.qy1y = -(3.0 / dx) * (GN_qy + GS_qy - GGy_qy) + S1y_qy
    return L


def _minmod3(a, b, c):
    s = np.sign(a)
    ok = (s == np.sign(b)) & (s == np.sign(c))
    return np.where(ok, s * np.minimum(np.minimum(np.abs(a), np.abs(b)), np.abs(c)), 0.0)


def limit(U, bed, enable=True):
    """Krivodonova-localised generalized-minmod limiter on eta=h+z slopes and the
    discharge slopes [K18 Eqs. 30, 28; LF21 Eqs. 6-7]. Skips wet/dry fronts. In place."""
    if not enable:
        return
    z0, z1x, z1y = bed.z0, bed.z1x, bed.z1y
    eta0 = U.h0 + z0
    h0 = U.h0
    wet = h0 > TOL_HDRY
    # neighbour averages (reflective replicate)
    etaE = _E(eta0); etaW = _W(eta0); etaS = _S(eta0); etaN = _N(eta0)
    wetE = _E(wet); wetW = _W(wet); wetS = _S(wet); wetN = _N(wet)
    # --- x direction ---
    etaSlope = U.h1x + z1x
    denomx = (0.5) * np.maximum(np.abs(U.h0 - U.h1x * INV_SQRT3), np.abs(U.h0 + U.h1x * INV_SQRT3))
    denomx = np.where(denomx > TOL_HDRY, denomx, 1.0)
    dsE = np.abs((U.h0 + U.h1x) - (_E(U.h0) - _E(U.h1x))) / denomx
    dsW = np.abs((U.h0 - U.h1x) - (_W(U.h0) + _W(U.h1x))) / denomx
    limx = wet & wetE & wetW                                  # interior wet
    troubledx = limx & (np.maximum(dsE, dsW) > M_THR)         # Krivodonova shock
    eta_lim = _minmod3(etaSlope, etaE - eta0, eta0 - etaW)
    qx_lim = _minmod3(U.qx1x, _E(U.qx0) - U.qx0, U.qx0 - _W(U.qx0))
    qy_lim = _minmod3(U.qy1x, _E(U.qy0) - U.qy0, U.qy0 - _W(U.qy0))
    # discharge slopes are TVD-limited everywhere (stability); the surface (eta) slope
    # only where the shock detector fires, so smooth water keeps full 2nd-order depth.
    U.h1x = np.where(troubledx, eta_lim - z1x, U.h1x)
    U.qx1x = np.where(limx, qx_lim, U.qx1x)
    U.qy1x = np.where(limx, qy_lim, U.qy1x)
    # --- y direction ---
    etaSlopeY = U.h1y + z1y
    denomy = (0.5) * np.maximum(np.abs(U.h0 - U.h1y * INV_SQRT3), np.abs(U.h0 + U.h1y * INV_SQRT3))
    denomy = np.where(denomy > TOL_HDRY, denomy, 1.0)
    dsS = np.abs((U.h0 + U.h1y) - (_S(U.h0) - _S(U.h1y))) / denomy
    dsN = np.abs((U.h0 - U.h1y) - (_N(U.h0) + _N(U.h1y))) / denomy
    limy = wet & wetS & wetN
    troubledy = limy & (np.maximum(dsS, dsN) > M_THR)
    etaY_lim = _minmod3(etaSlopeY, etaS - eta0, eta0 - etaN)
    qxY_lim = _minmod3(U.qx1y, _S(U.qx0) - U.qx0, U.qx0 - _N(U.qx0))
    qyY_lim = _minmod3(U.qy1y, _S(U.qy0) - U.qy0, U.qy0 - _N(U.qy0))
    U.h1y = np.where(troubledy, etaY_lim - z1y, U.h1y)
    U.qx1y = np.where(limy, qxY_lim, U.qx1y)
    U.qy1y = np.where(limy, qyY_lim, U.qy1y)


def _clamp_dry(U):
    """Remove negative-depth overshoot, and zero discharge in (near-)dry cells while
    keeping their (tiny, mass-conserving) depth. Slopes are also dropped there."""
    neg = U.h0 < 0.0
    U.h0 = np.where(neg, 0.0, U.h0)
    thin = U.h0 < TOL_HDRY                       # (near-)dry: carry depth, no momentum
    for n in ("h1x", "h1y", "qx1x", "qx1y", "qy1x", "qy1y"):
        setattr(U, n, np.where(thin, 0.0, getattr(U, n)))
    for n in ("qx0", "qy0"):
        setattr(U, n, np.where(thin, 0.0, getattr(U, n)))


def _front_first_order(U, bed):
    """Drop wet/dry-front cells (dry, or adjacent to a dry cell) to first order for the
    DISCHARGE, while holding the free surface flat (h-slope = -z-slope). Clamping a
    planar depth slope at a partially-dry cell injects spurious momentum, so the front
    runs with piecewise-constant discharge (FV1-like); keeping the hydrostatic depth
    slope rather than zeroing it preserves a flat surface eta=h+z over sloped terrain,
    so the front stays well-balanced. On flat ground (z-slope 0) this is exactly FV1."""
    dry = U.h0 <= TOL_HDRY
    near = dry | _E(dry) | _W(dry) | _N(dry) | _S(dry)
    U.h1x = np.where(near, -bed.z1x, U.h1x)
    U.h1y = np.where(near, -bed.z1y, U.h1y)
    for n in ("qx1x", "qx1y", "qy1x", "qy1y"):
        setattr(U, n, np.where(near, 0.0, getattr(U, n)))


def dt_cfl(U, dx):
    wet = U.h0 > TOL_HDRY
    if not np.any(wet):
        return None
    h = U.h0[wet]
    u = np.abs(U.qx0[wet] / h); v = np.abs(U.qy0[wet] / h)
    c = np.sqrt(G * h)
    smax = max(float(np.max(u + c)), float(np.max(v + c)))
    return CFL * dx / smax if smax > 0 else None


def step_dg2(U, bed, dt, limiter=True):
    """One SSP-RK2 (Heun) step [KL12 Eq. 10], limiter + wet/dry each stage."""
    _front_first_order(U, bed)
    limit(U, bed, limiter)
    L1 = operator(U, bed)
    U1 = U.copy().axpy(dt, L1)
    _clamp_dry(U1)
    _front_first_order(U1, bed)
    limit(U1, bed, limiter)
    L2 = operator(U1, bed)
    for n in DG2State.NAMES:
        setattr(U, n, 0.5 * getattr(U, n) + 0.5 * (getattr(U1, n) + dt * getattr(L2, n)))
    _clamp_dry(U)
    return U


def simulate_dg2(z_cell, h0, dx, sim_time, dt_max=5.0, limiter=True, fv1=False):
    """Run a closed-wall DG2 (or FV1 if fv1=True) simulation from cell-centre depth h0.
    Returns (U, bed, stats). FV1 forces the slope modes to zero every stage."""
    bed = Bed(z_cell, dx)
    ny, nx = bed.z0.shape
    U = DG2State((ny, nx))
    # initialise modes from a flat surface where wet, else dry (nodal rule reduces to this
    # for a cell-constant initial depth; slopes follow the bed so eta is flat)
    U.h0 = np.maximum(np.asarray(h0, float), 0.0)
    eta0 = U.h0 + bed.z0
    wet = U.h0 > TOL_HDRY
    U.h1x = np.where(wet, -bed.z1x, 0.0)      # flat surface: eta slope 0 -> h slope = -z slope
    U.h1y = np.where(wet, -bed.z1y, 0.0)
    _ = eta0
    t = 0.0; steps = 0
    vol0 = float(np.sum(U.h0)) * dx * dx
    while t < sim_time:
        dt = dt_cfl(U, dx)
        dt = dt_max if dt is None else min(dt, dt_max)
        dt = min(dt, sim_time - t)
        if dt <= 0:
            break
        if fv1:
            for n in ("h1x", "h1y", "qx1x", "qx1y", "qy1x", "qy1y"):
                setattr(U, n, np.zeros_like(getattr(U, n)))
        step_dg2(U, bed, dt, limiter=limiter and not fv1)
        if fv1:
            for n in ("h1x", "h1y", "qx1x", "qx1y", "qy1x", "qy1y"):
                setattr(U, n, np.zeros_like(getattr(U, n)))
        t += dt; steps += 1
    vol1 = float(np.sum(U.h0)) * dx * dx
    u = _vel(U.h0, U.qx0); v = _vel(U.h0, U.qy0)
    stats = {"steps": steps, "t_end": t, "vol0": vol0, "vol1": vol1,
             "mass_err": vol1 - vol0, "peak_speed": float(np.max(np.sqrt(u * u + v * v))),
             "max_depth": float(np.max(U.h0))}
    return U, bed, stats
