// Bit-identical C++17/OpenMP build of segais/dg2/scheme2d.py (one SSP-RK2 step).
//
// Mirrors scheme2d.py operation for operation so the two builds agree to the last
// bit (np.array_equal). The only cross-cell hazard is limit(), which reads the
// neighbour depth slopes it also writes; it is done with read-from-input /
// write-to-output buffers, matching NumPy's "compute all from the original, then
// assign" semantics. Every other sweep is per-cell and elementwise.
//
// dt is passed in (computed by the identical NumPy dt_cfl in the driver), so no
// floating reduction happens here and parity does not depend on summation order.
//
// Parity is for FINITE inputs (the only contract a flood run needs, and what the core
// kernel assumes too): every sqrt argument is clamped >= 0 and every division is
// zero-guarded, so no NaN/inf is produced internally. vmax/vmin/sign0 below do NOT
// propagate a NaN the way np.maximum/np.sign do, so a NaN deliberately seeded into the
// initial state is the one case where the two builds could differ -- not a reachable
// state from real depth/bed data.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
struct Config {
    int32_t ny, nx, limiter;
    double dx, g, tol_hdry, tol_face, inv_sqrt3, m_thr;
};
}  // extern "C"

static inline double vmax(double a, double b) { return a >= b ? a : b; }
static inline double vmin(double a, double b) { return a <= b ? a : b; }
static inline double sign0(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }

// desingularised velocity q/h (scheme2d._vel): q/h where h > tol_hdry, else 0
static inline double vel(double h, double q, double tol) { return h > tol ? q / h : 0.0; }

// nine mode arrays, in the DG2State.NAMES order
struct Modes {
    double *h0, *h1x, *h1y, *qx0, *qx1x, *qx1y, *qy0, *qy1x, *qy1y;
};

// edge-clamped neighbour indices
static inline int cl(int i, int lo, int hi) { return i < lo ? lo : (i > hi ? hi : i); }

static void minmod3(double a, double b, double c, double &out) {
    double s = sign0(a);
    bool ok = (s == sign0(b)) && (s == sign0(c));
    out = ok ? s * vmin(vmin(std::fabs(a), std::fabs(b)), std::fabs(c)) : 0.0;
}

// HLL flux for the 1D normal Riemann problem (scheme2d._hll_normal). Dry-aware.
static inline void hll_normal(const Config &c, double hL, double qnL, double qtL,
                              double hR, double qnR, double qtR,
                              double &Fh, double &Fn, double &Ft) {
    const double g = c.g, tolf = c.tol_face, tolh = c.tol_hdry;
    hL = vmax(hL, 0.0); hR = vmax(hR, 0.0);
    double uL = vel(hL, qnL, tolh), uR = vel(hR, qnR, tolh);
    double cL = std::sqrt(g * hL), cR = std::sqrt(g * hR);
    bool dryL = hL <= tolf, dryR = hR <= tolf;
    double ustar = 0.5 * (uL + uR) + cL - cR;
    double cstar = 0.5 * (cL + cR) + 0.25 * (uL - uR);
    double SL = dryL ? (uR - 2.0 * cR) : vmin(uL - cL, ustar - cstar);
    double SR = dryR ? (uL + 2.0 * cL) : vmax(uR + cR, ustar + cstar);
    double FhL = qnL, FhR = qnR;
    double FnL = qnL * uL + 0.5 * g * hL * hL, FnR = qnR * uR + 0.5 * g * hR * hR;
    double FtL = qtL * uL, FtR = qtR * uR;
    double denom = (SR - SL == 0.0) ? 1.0 : (SR - SL);
    // pick(FL,FR,UL,UR): SL>=0 -> FL ; SR<=0 -> FR ; else HLL middle
    double midh = (SR * FhL - SL * FhR + SL * SR * (hR - hL)) / denom;
    double midn = (SR * FnL - SL * FnR + SL * SR * (qnR - qnL)) / denom;
    double midt = (SR * FtL - SL * FtR + SL * SR * (qtR - qtL)) / denom;
    Fh = SL >= 0.0 ? FhL : (SR <= 0.0 ? FhR : midh);
    Fn = SL >= 0.0 ? FnL : (SR <= 0.0 ? FnR : midn);
    Ft = SL >= 0.0 ? FtL : (SR <= 0.0 ? FtR : midt);
    if (dryL && dryR) { Fh = 0.0; Fn = 0.0; Ft = 0.0; }
}

// hydrostatic face reconstruction (scheme2d._recon_face), then HLL. In = inside limit.
static inline void recon_hll(const Config &c, double hIn, double qnIn, double qtIn, double zIn,
                             double hOut, double qnOut, double qtOut, double zOut,
                             double &Fh, double &Fn, double &Ft) {
    const double tolh = c.tol_hdry;
    double zface = vmax(zIn, zOut);
    double etaIn = hIn + zIn, etaOut = hOut + zOut;
    double hsIn = vmax(0.0, etaIn - zface);
    double hsOut = vmax(0.0, etaOut - zface);
    double uIn = vel(hIn, qnIn, tolh), utIn = vel(hIn, qtIn, tolh);
    double uOut = vel(hOut, qnOut, tolh), utOut = vel(hOut, qtOut, tolh);
    hll_normal(c, hsIn, hsIn * uIn, hsIn * utIn, hsOut, hsOut * uOut, hsOut * utOut, Fh, Fn, Ft);
}

// ---- scheme2d._front_first_order (in place; reads only h0) --------------------------
static void front_first_order(const Config &c, Modes &U, const double *z1x, const double *z1y) {
    const int ny = c.ny, nx = c.nx; const double tol = c.tol_hdry;
    std::vector<uint8_t> dry((size_t)ny * nx);
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) dry[(size_t)i * nx + j] = U.h0[(size_t)i * nx + j] <= tol;
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) {
            size_t k = (size_t)i * nx + j;
            bool near = dry[k] || dry[(size_t)i * nx + cl(j + 1, 0, nx - 1)] ||
                        dry[(size_t)i * nx + cl(j - 1, 0, nx - 1)] ||
                        dry[(size_t)cl(i - 1, 0, ny - 1) * nx + j] ||
                        dry[(size_t)cl(i + 1, 0, ny - 1) * nx + j];
            if (near) {
                U.h1x[k] = -z1x[k]; U.h1y[k] = -z1y[k];
                U.qx1x[k] = 0.0; U.qx1y[k] = 0.0; U.qy1x[k] = 0.0; U.qy1y[k] = 0.0;
            }
        }
}

// ---- scheme2d.limit (Krivodonova-localised minmod; in/out separated) ----------------
static void limit(const Config &c, Modes &U, const double *z0, const double *z1x,
                  const double *z1y) {
    if (!c.limiter) return;
    const int ny = c.ny, nx = c.nx;
    const double tol = c.tol_hdry, invs = c.inv_sqrt3, mthr = c.m_thr;
    const size_t N = (size_t)ny * nx;
    std::vector<double> oh1x(N), oh1y(N), oqx1x(N), oqx1y(N), oqy1x(N), oqy1y(N);
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) {
            size_t k = (size_t)i * nx + j;
            size_t kE = (size_t)i * nx + cl(j + 1, 0, nx - 1);
            size_t kW = (size_t)i * nx + cl(j - 1, 0, nx - 1);
            size_t kS = (size_t)cl(i + 1, 0, ny - 1) * nx + j;
            size_t kN = (size_t)cl(i - 1, 0, ny - 1) * nx + j;
            double h0 = U.h0[k];
            double eta0 = h0 + z0[k];
            bool wet = h0 > tol;
            bool wetE = U.h0[kE] > tol, wetW = U.h0[kW] > tol;
            bool wetS = U.h0[kS] > tol, wetN = U.h0[kN] > tol;
            double etaE = U.h0[kE] + z0[kE], etaW = U.h0[kW] + z0[kW];
            double etaS = U.h0[kS] + z0[kS], etaN = U.h0[kN] + z0[kN];
            // --- x direction ---
            double etaSlope = U.h1x[k] + z1x[k];
            double denomx = 0.5 * vmax(std::fabs(h0 - U.h1x[k] * invs), std::fabs(h0 + U.h1x[k] * invs));
            denomx = denomx > tol ? denomx : 1.0;
            double dsE = std::fabs((h0 + U.h1x[k]) - (U.h0[kE] - U.h1x[kE])) / denomx;
            double dsW = std::fabs((h0 - U.h1x[k]) - (U.h0[kW] + U.h1x[kW])) / denomx;
            bool limx = wet && wetE && wetW;
            bool troubledx = limx && (vmax(dsE, dsW) > mthr);
            double eta_lim; minmod3(etaSlope, etaE - eta0, eta0 - etaW, eta_lim);
            double qx_lim; minmod3(U.qx1x[k], U.qx0[kE] - U.qx0[k], U.qx0[k] - U.qx0[kW], qx_lim);
            double qy_lim; minmod3(U.qy1x[k], U.qy0[kE] - U.qy0[k], U.qy0[k] - U.qy0[kW], qy_lim);
            oh1x[k] = troubledx ? (eta_lim - z1x[k]) : U.h1x[k];
            oqx1x[k] = limx ? qx_lim : U.qx1x[k];
            oqy1x[k] = limx ? qy_lim : U.qy1x[k];
            // --- y direction ---
            double etaSlopeY = U.h1y[k] + z1y[k];
            double denomy = 0.5 * vmax(std::fabs(h0 - U.h1y[k] * invs), std::fabs(h0 + U.h1y[k] * invs));
            denomy = denomy > tol ? denomy : 1.0;
            double dsS = std::fabs((h0 + U.h1y[k]) - (U.h0[kS] - U.h1y[kS])) / denomy;
            double dsN = std::fabs((h0 - U.h1y[k]) - (U.h0[kN] + U.h1y[kN])) / denomy;
            bool limy = wet && wetS && wetN;
            bool troubledy = limy && (vmax(dsS, dsN) > mthr);
            double etaY_lim; minmod3(etaSlopeY, etaS - eta0, eta0 - etaN, etaY_lim);
            double qxY_lim; minmod3(U.qx1y[k], U.qx0[kS] - U.qx0[k], U.qx0[k] - U.qx0[kN], qxY_lim);
            double qyY_lim; minmod3(U.qy1y[k], U.qy0[kS] - U.qy0[k], U.qy0[k] - U.qy0[kN], qyY_lim);
            oh1y[k] = troubledy ? (etaY_lim - z1y[k]) : U.h1y[k];
            oqx1y[k] = limy ? qxY_lim : U.qx1y[k];
            oqy1y[k] = limy ? qyY_lim : U.qy1y[k];
        }
    std::memcpy(U.h1x, oh1x.data(), N * sizeof(double));
    std::memcpy(U.h1y, oh1y.data(), N * sizeof(double));
    std::memcpy(U.qx1x, oqx1x.data(), N * sizeof(double));
    std::memcpy(U.qx1y, oqx1y.data(), N * sizeof(double));
    std::memcpy(U.qy1x, oqy1x.data(), N * sizeof(double));
    std::memcpy(U.qy1y, oqy1y.data(), N * sizeof(double));
}

// ---- hybrid._apply_fv1 (in place, per-cell): force masked cells to FV1 this stage ----
// Hold the free surface flat (h-slope = -z-slope) and zero discharge slopes where masked.
static void apply_fv1(const Config &c, Modes &U, const double *z1x, const double *z1y,
                      const uint8_t *mask) {
    const int ny = c.ny, nx = c.nx;
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) {
            size_t k = (size_t)i * nx + j;
            if (mask[k]) {
                U.h1x[k] = -z1x[k]; U.h1y[k] = -z1y[k];
                U.qx1x[k] = 0.0; U.qx1y[k] = 0.0; U.qy1x[k] = 0.0; U.qy1y[k] = 0.0;
            }
        }
}

// ---- scheme2d._clamp_dry (in place, per-cell) ---------------------------------------
static void clamp_dry(const Config &c, Modes &U) {
    const int ny = c.ny, nx = c.nx; const double tol = c.tol_hdry;
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) {
            size_t k = (size_t)i * nx + j;
            if (U.h0[k] < 0.0) U.h0[k] = 0.0;
            if (U.h0[k] < tol) {
                U.h1x[k] = 0.0; U.h1y[k] = 0.0; U.qx1x[k] = 0.0; U.qx1y[k] = 0.0;
                U.qy1x[k] = 0.0; U.qy1y[k] = 0.0; U.qx0[k] = 0.0; U.qy0[k] = 0.0;
            }
        }
}

// ---- scheme2d.operator -> L (nine residual arrays) ----------------------------------
static void apply_operator(const Config &c, const Modes &U, const double *z0,
                           const double *z1x, const double *z1y, Modes &L) {
    const int ny = c.ny, nx = c.nx;
    const double dx = c.dx, g = c.g, invs = c.inv_sqrt3;
    const size_t N = (size_t)ny * nx;
    // wet/dry depth-slope re-definition (scheme2d._wellbalanced_slopes): rebuild h1x,h1y
    std::vector<double> h1x(N), h1y(N);
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) {
            size_t k = (size_t)i * nx + j;
            double hp = vmax(U.h0[k] + U.h1x[k], 0.0), hm = vmax(U.h0[k] - U.h1x[k], 0.0);
            h1x[k] = 0.5 * (hp - hm);
            double hpy = vmax(U.h0[k] + U.h1y[k], 0.0), hmy = vmax(U.h0[k] - U.h1y[k], 0.0);
            h1y[k] = 0.5 * (hpy - hmy);
        }
    // x faces: (ny, nx+1)
    std::vector<double> Fx_h((size_t)ny * (nx + 1), 0.0), Fx_qx((size_t)ny * (nx + 1), 0.0),
        Fx_qy((size_t)ny * (nx + 1), 0.0);
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i) {
        for (int f = 1; f < nx; ++f) {       // interior face between cell f-1 (E) and f (W)
            size_t kl = (size_t)i * nx + (f - 1), kr = (size_t)i * nx + f;
            double hL = U.h0[kl] + h1x[kl], qnL = U.qx0[kl] + U.qx1x[kl];
            double qtL = U.qy0[kl] + U.qy1x[kl], zL = z0[kl] + z1x[kl];
            double hR = U.h0[kr] - h1x[kr], qnR = U.qx0[kr] - U.qx1x[kr];
            double qtR = U.qy0[kr] - U.qy1x[kr], zR = z0[kr] - z1x[kr];
            double Fh, Fn, Ft;
            recon_hll(c, hL, qnL, qtL, zL, hR, qnR, qtR, zR, Fh, Fn, Ft);
            size_t ff = (size_t)i * (nx + 1) + f;
            Fx_h[ff] = Fh; Fx_qx[ff] = Fn; Fx_qy[ff] = Ft;
        }
        // reflective walls: normal momentum = 0.5 g h_edge^2 (h_edge from W/E limit, clamped)
        double hWall_w = vmax(U.h0[(size_t)i * nx + 0] - h1x[(size_t)i * nx + 0], 0.0);
        double hWall_e = vmax(U.h0[(size_t)i * nx + (nx - 1)] + h1x[(size_t)i * nx + (nx - 1)], 0.0);
        Fx_qx[(size_t)i * (nx + 1) + 0] = 0.5 * g * hWall_w * hWall_w;
        Fx_qx[(size_t)i * (nx + 1) + nx] = 0.5 * g * hWall_e * hWall_e;
    }
    // y faces: (ny+1, nx). +y toward higher row.
    std::vector<double> Fy_h((size_t)(ny + 1) * nx, 0.0), Fy_qy((size_t)(ny + 1) * nx, 0.0),
        Fy_qx((size_t)(ny + 1) * nx, 0.0);
    #pragma omp parallel for
    for (int j = 0; j < nx; ++j) {
        for (int f = 1; f < ny; ++f) {       // low-row cell f-1 (S limit) vs high-row f (N limit)
            size_t kl = (size_t)(f - 1) * nx + j, kr = (size_t)f * nx + j;
            double hL = U.h0[kl] + h1y[kl], qnL = U.qy0[kl] + U.qy1y[kl];
            double qtL = U.qx0[kl] + U.qx1y[kl], zL = z0[kl] + z1y[kl];
            double hR = U.h0[kr] - h1y[kr], qnR = U.qy0[kr] - U.qy1y[kr];
            double qtR = U.qx0[kr] - U.qx1y[kr], zR = z0[kr] - z1y[kr];
            double Gh, Gn, Gt;
            recon_hll(c, hL, qnL, qtL, zL, hR, qnR, qtR, zR, Gh, Gn, Gt);
            size_t ff = (size_t)f * nx + j;
            Fy_h[ff] = Gh; Fy_qy[ff] = Gn; Fy_qx[ff] = Gt;
        }
        double hWall_n = vmax(U.h0[(size_t)0 * nx + j] - h1y[(size_t)0 * nx + j], 0.0);
        double hWall_s = vmax(U.h0[(size_t)(ny - 1) * nx + j] + h1y[(size_t)(ny - 1) * nx + j], 0.0);
        Fy_qy[(size_t)0 * nx + j] = 0.5 * g * hWall_n * hWall_n;
        Fy_qy[(size_t)ny * nx + j] = 0.5 * g * hWall_s * hWall_s;
    }
    // assemble per cell: face differences + centreline Gauss fluxes + bed-slope sources
    #pragma omp parallel for
    for (int i = 0; i < ny; ++i)
        for (int j = 0; j < nx; ++j) {
            size_t k = (size_t)i * nx + j;
            size_t fe = (size_t)i * (nx + 1) + (j + 1), fw = (size_t)i * (nx + 1) + j;
            size_t gn = (size_t)(i + 1) * nx + j, gs = (size_t)i * nx + j;
            double FE_h = Fx_h[fe], FW_h = Fx_h[fw];
            double FE_qx = Fx_qx[fe], FW_qx = Fx_qx[fw];
            double FE_qy = Fx_qy[fe], FW_qy = Fx_qy[fw];
            double GN_h = Fy_h[gn], GS_h = Fy_h[gs];
            double GN_qy = Fy_qy[gn], GS_qy = Fy_qy[gs];
            double GN_qx = Fy_qx[gn], GS_qx = Fy_qx[gs];
            // centreline Gauss physical fluxes (scheme2d.gauss_x / gauss_y), sum of the two points
            // gauss_x(sign): h=max(h0+sign*h1x/sqrt3,0); phys_x -> (qx, qx*u+0.5 g h^2, qy*u)
            double FGx_h = 0.0, FGx_qx = 0.0, FGx_qy = 0.0;
            for (double sgn : {-1.0, 1.0}) {
                double h = vmax(U.h0[k] + sgn * h1x[k] * invs, 0.0);
                double qx = U.qx0[k] + sgn * U.qx1x[k] * invs;
                double qy = U.qy0[k] + sgn * U.qy1x[k] * invs;
                double u = vel(h, qx, c.tol_hdry);
                FGx_h += qx; FGx_qx += qx * u + 0.5 * g * h * h; FGx_qy += qy * u;
            }
            double GGy_h = 0.0, GGy_qx = 0.0, GGy_qy = 0.0;
            for (double sgn : {-1.0, 1.0}) {
                double h = vmax(U.h0[k] + sgn * h1y[k] * invs, 0.0);
                double qx = U.qx0[k] + sgn * U.qx1y[k] * invs;
                double qy = U.qy0[k] + sgn * U.qy1y[k] * invs;
                double v = vel(h, qy, c.tol_hdry);
                GGy_h += qy; GGy_qx += qx * v; GGy_qy += qy * v + 0.5 * g * h * h;
            }
            double S0_qx = -g * U.h0[k] * (2.0 * z1x[k] / dx);
            double S0_qy = -g * U.h0[k] * (2.0 * z1y[k] / dx);
            double S1x_qx = -(2.0 * g * z1x[k] / dx) * h1x[k];    // well-balanced (rebuilt) slope
            double S1y_qy = -(2.0 * g * z1y[k] / dx) * h1y[k];
            L.h0[k] = -(FE_h - FW_h) / dx - (GN_h - GS_h) / dx;
            L.qx0[k] = -(FE_qx - FW_qx) / dx - (GN_qx - GS_qx) / dx + S0_qx;
            L.qy0[k] = -(FE_qy - FW_qy) / dx - (GN_qy - GS_qy) / dx + S0_qy;
            L.h1x[k] = -(3.0 / dx) * (FE_h + FW_h - FGx_h);
            L.qx1x[k] = -(3.0 / dx) * (FE_qx + FW_qx - FGx_qx) + S1x_qx;
            L.qy1x[k] = -(3.0 / dx) * (FE_qy + FW_qy - FGx_qy);
            L.h1y[k] = -(3.0 / dx) * (GN_h + GS_h - GGy_h);
            L.qx1y[k] = -(3.0 / dx) * (GN_qx + GS_qx - GGy_qx);
            L.qy1y[k] = -(3.0 / dx) * (GN_qy + GS_qy - GGy_qy) + S1y_qy;
        }
    (void)L; (void)N;
}

extern "C" {

int dg2_has_openmp() {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int dg2_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n; return 1;
#endif
}

// Shared SSP-RK2 (Heun) step body (scheme2d.step_dg2 / hybrid._step_masked). When mask
// is non-null, the masked cells are forced to FV1 after each _front_first_order, exactly
// as hybrid._apply_fv1 does (and the hybrid driver always limits, so c.limiter is set by
// the caller). c is taken by value so the masked wrapper's limiter override stays local.
static void do_step(Config c, Modes &U, const double *z0, const double *z1x,
                    const double *z1y, double dt, const uint8_t *mask) {
    const size_t N = (size_t)c.ny * c.nx;
    std::vector<double> buf(N * 9), l1(N * 9), l2(N * 9);
    double *b = buf.data();
    Modes U1{b, b+N, b+2*N, b+3*N, b+4*N, b+5*N, b+6*N, b+7*N, b+8*N};
    double *p1 = l1.data();
    Modes L1{p1, p1+N, p1+2*N, p1+3*N, p1+4*N, p1+5*N, p1+6*N, p1+7*N, p1+8*N};
    double *p2 = l2.data();
    Modes L2{p2, p2+N, p2+2*N, p2+3*N, p2+4*N, p2+5*N, p2+6*N, p2+7*N, p2+8*N};
    double *Uarr[9] = {U.h0, U.h1x, U.h1y, U.qx0, U.qx1x, U.qx1y, U.qy0, U.qy1x, U.qy1y};
    double *U1arr[9] = {U1.h0, U1.h1x, U1.h1y, U1.qx0, U1.qx1x, U1.qx1y, U1.qy0, U1.qy1x, U1.qy1y};
    double *L1arr[9] = {L1.h0, L1.h1x, L1.h1y, L1.qx0, L1.qx1x, L1.qx1y, L1.qy0, L1.qy1x, L1.qy1y};
    double *L2arr[9] = {L2.h0, L2.h1x, L2.h1y, L2.qx0, L2.qx1x, L2.qx1y, L2.qy0, L2.qy1x, L2.qy1y};

    front_first_order(c, U, z1x, z1y);
    if (mask) apply_fv1(c, U, z1x, z1y, mask);
    limit(c, U, z0, z1x, z1y);
    apply_operator(c, U, z0, z1x, z1y, L1);
    #pragma omp parallel for
    for (int m = 0; m < 9; ++m)
        for (size_t k = 0; k < N; ++k) U1arr[m][k] = Uarr[m][k] + dt * L1arr[m][k];
    clamp_dry(c, U1);
    front_first_order(c, U1, z1x, z1y);
    if (mask) apply_fv1(c, U1, z1x, z1y, mask);
    limit(c, U1, z0, z1x, z1y);
    apply_operator(c, U1, z0, z1x, z1y, L2);
    #pragma omp parallel for
    for (int m = 0; m < 9; ++m)
        for (size_t k = 0; k < N; ++k)
            Uarr[m][k] = 0.5 * Uarr[m][k] + 0.5 * (U1arr[m][k] + dt * L2arr[m][k]);
    clamp_dry(c, U);
}

// One SSP-RK2 step, plain DG2 (scheme2d.step_dg2). limiter from cfg.
void dg2_step(const Config *cfg, double dt,
              double *h0, double *h1x, double *h1y,
              double *qx0, double *qx1x, double *qx1y,
              double *qy0, double *qy1x, double *qy1y,
              const double *z0, const double *z1x, const double *z1y) {
    Modes U{h0, h1x, h1y, qx0, qx1x, qx1y, qy0, qy1x, qy1y};
    do_step(*cfg, U, z0, z1x, z1y, dt, nullptr);
}

// One SSP-RK2 step with the masked cells forced to FV1 each stage (hybrid._step_masked).
// fv1_mask is a (ny*nx) uint8 array; the hybrid driver always limits, so force it on.
void dg2_step_masked(const Config *cfg, double dt,
                     double *h0, double *h1x, double *h1y,
                     double *qx0, double *qx1x, double *qx1y,
                     double *qy0, double *qy1x, double *qy1y,
                     const double *z0, const double *z1x, const double *z1y,
                     const uint8_t *fv1_mask) {
    Config c = *cfg; c.limiter = 1;
    Modes U{h0, h1x, h1y, qx0, qx1x, qx1y, qy0, qy1x, qy1y};
    do_step(c, U, z0, z1x, z1y, dt, fv1_mask);
}

}  // extern "C"
