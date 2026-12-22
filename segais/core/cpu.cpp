// C++17 / OpenMP build of the Segais local-inertial core.
//
// Mirrors segais/core/scheme.py operation for operation so the two builds are
// bit-identical for the same inputs (compile with -ffp-contract=off, no fast-math):
//  - every min/max/clamp is the same select as the NumPy np.where;
//  - hf^(7/3) = hf*hf*cbrt(hf) with the same integer-bit seed and fixed Newton steps;
//  - reductions that reach results are max (order-free) or left-to-right sums done
//    row by row and then over the rows in order, so the thread count never matters.
//
// Layout (row-major, row 0 = north): h, z, n, valid: ny*nx.
// qx: ny*(nx+1), face west of cell (j,i). qy: (ny+1)*nx, face north of cell (j,i).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

struct Config {
    int32_t ny, nx;
    int32_t theta_mode;   // 0 fixed, 1 adaptive
    int32_t ramp;         // 0 none, 1 depth, 2 froude
    int32_t fric2d;
    int32_t free_n, free_s, free_e, free_w;
    int32_t cbrt_iters;
    double dx, theta, g, h_dry, h_max, h_vel, h_ramp, conv_cap;
    // section 9 thresholds, mirrored from params.H_CHECK and params.DROP_RATIO
    // (cpu.py fills them from params, so the two builds cannot disagree)
    double h_check, drop_ratio;
    double fr_low, fr_high;   // HYB Froude ramp bounds (params.FR_LOW, FR_HIGH)
};

}  // extern "C"

namespace {

inline double vmax(double a, double b) { return a >= b ? a : b; }
inline double vmin(double a, double b) { return a <= b ? a : b; }
inline double clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

inline double pow73(double h, int iters) {
    uint64_t b;
    std::memcpy(&b, &h, sizeof b);
    b = b / 3u + 0x2A9F7893782DA1CEull;
    double x;
    std::memcpy(&x, &b, sizeof x);
    for (int k = 0; k < iters; ++k) x = (2.0 * x + h / (x * x)) / 3.0;
    return (h * h) * x;
}

inline double cap_conv(double dtC, double qw, double conv_cap) {
    double cap = conv_cap * std::fabs(qw);
    return dtC > cap ? cap : (dtC < -cap ? -cap : dtC);
}

// Section 4 before the cap: r*C for one wet face. F, Fw, Fe already resolved.
inline double conv_rc(const Config& c, double q, double hf, double F, double Fw, double Fe) {
    double C = q > 0 ? (F - Fw) / c.dx : (q < 0 ? (Fe - F) / c.dx : 0.0);
    double r;
    if (c.ramp == 1) {
        r = vmin(hf / c.h_ramp, 1.0);            // depth ramp (COC, COH)
    } else {                                      // ramp == 2: Froude ramp (HYB)
        const double u = q / hf;
        const double fr = std::fabs(u) / std::sqrt(c.g * hf);
        r = clamp((fr - c.fr_low) / (c.fr_high - c.fr_low), 0.0, 1.0);
    }
    return r * C;
}

// Section 2 for one wet interior face.
inline double face_new(const Config& c, double dt, double hf, double S, double q,
                       double qa, double qb, double qp, double nf2, double Cr) {
    const double hfc = vmin(hf, c.h_max);
    const double Q = c.fric2d ? std::sqrt(q * q + qp * qp) : std::fabs(q);
    const double gdt = c.g * dt;
    const double denom = 1.0 + gdt * nf2 * Q / pow73(hfc, c.cbrt_iters);
    const double press = c.g * hfc * dt * S;
    double th;
    if (c.theta_mode == 1) {
        th = 1.0 - (dt / c.dx) * vmin(std::fabs(q) / hf, std::sqrt(c.g * hf));
        th = clamp(th, 0.0, 1.0);
    } else {
        th = c.theta;
    }
    const double qw = th * q + (1.0 - th) / 2.0 * (qa + qb);
    double qn;
    if (c.ramp != 0) qn = (qw - press - cap_conv(dt * Cr, qw, c.conv_cap)) / denom;
    else qn = (qw - press) / denom;
    const bool up = ((qn > 0) && (S > 0)) || ((qn < 0) && (S < 0));
    if (up && th < 1.0) {
        if (c.ramp != 0) qn = (q - press - cap_conv(dt * Cr, q, c.conv_cap)) / denom;
        else qn = (q - press) / denom;
    }
    return qn;
}

// Section 6 FREE edge face. Returns the signed new q.
inline double edge_new(const Config& c, double dt, double hc, double etac, double etain,
                       bool validc, double n2, double qprev, double qp, int sign) {
    const bool wet = validc && (hc > c.h_dry);
    double qn = 0.0;
    if (wet) {
        const double hfc = vmin(hc, c.h_max);
        const double eg = etac - std::fabs(etac - etain);
        const double So = (eg - etac) / c.dx;
        const double qo = std::fabs(qprev);
        const double Q = c.fric2d ? std::sqrt(qo * qo + qp * qp) : qo;
        const double gdt = c.g * dt;
        const double denom = 1.0 + gdt * n2 * Q / pow73(hfc, c.cbrt_iters);
        qn = (qo - c.g * hfc * dt * So) / denom;
        qn = qn > 0 ? qn : 0.0;
    }
    return sign > 0 ? qn : -qn;
}

inline double spd(double q, double hf, double h_vel) {
    return hf > h_vel ? std::fabs(q) / hf : 0.0;
}

inline double froude(double q, double hf, double h_vel, double g) {
    return hf > h_vel ? (std::fabs(q) / hf) / std::sqrt(g * hf) : 0.0;
}

// [C19] Sec. 7.2 for one face with flow from cell 1 to cell 2. Flags a bed drop
// z1 - z2 > drop_ratio*h1 and returns |dH/h1| = F1^2/2 (beta^2 - 2 beta)/(1 - beta)^2
// (Eq. 60), beta = (z2 - z1)/h1. Returns -1 when the face is not checked (h1 <= h_check)
// and 0 when Eq. 60 does not apply: supercritical flow (F1 >= 1), or a rise the flow
// cannot pass without choking, beta > 1 + F1^2/2 - 1.5 F1^(2/3) (specific energy). The
// choke test is written as (s/1.5)^3 >= F1^2 with s = 1 + F1^2/2 - beta, so it uses no
// cube root and the NumPy build gives the same bits. Past the choke point Eq. 60's
// denominator (1 - beta)^2 goes to 0 and the ratio has no meaning.
inline double face_check(const Config& c, double h1, double z1, double z2, double u1,
                         uint8_t* drop) {
    if (!(h1 > c.h_check)) return -1.0;
    if (z1 - z2 > c.drop_ratio * h1) *drop = 1;
    const double beta = (z2 - z1) / h1;
    const double f2 = u1 * u1 / (c.g * h1);
    if (!(f2 < 1.0)) return HUGE_VAL;  // supercritical: outside the model, counted apart
    const double s = 1.0 + f2 / 2.0 - beta;
    const double s3 = s / 1.5;
    if (!(s > 0.0) || !(s3 * s3 * s3 >= f2)) return 0.0;
    return std::fabs(f2 / 2.0 * (beta * beta - 2.0 * beta) / ((1.0 - beta) * (1.0 - beta)));
}

}  // namespace

extern "C" {

int core_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

int core_has_openmp() {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

// One step without sources. Reads h, qx, qy; writes the new faces into nqx, nqy and the
// new depth into h. Work arrays: hfx/Fx (size of qx), hfy/Fy (size of qy), wetx, wety, f.
// Returns the left-to-right sum of |q| over the FREE edge faces (sides N, S, E, W).
double core_step(const Config* cp, double dt,
                 const double* z, const double* n, const uint8_t* valid,
                 double* h, const double* qx, const double* qy, double* nqx, double* nqy,
                 double* hfx, double* Fx, uint8_t* wetx,
                 double* hfy, double* Fy, uint8_t* wety, double* f) {
    const Config& c = *cp;
    const int ny = c.ny, nx = c.nx, nx1 = nx + 1;
    const bool conv = c.ramp != 0;

    // ---- pass 1: interior face depth, wet flag, momentum flux F (previous q)
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int k = 1; k < nx; ++k) {
            const int L = j * nx + k - 1, R = L + 1, fi = j * nx1 + k;
            const double hf = vmax(z[L] + h[L], z[R] + h[R]) - vmax(z[L], z[R]);
            const bool wet = valid[L] && valid[R] && hf > c.h_dry;
            hfx[fi] = hf;
            wetx[fi] = wet;
            if (conv) {
                const double hfs = wet ? hf : 1.0;
                const double q = qx[fi];
                const double u = q / hfs;
                Fx[fi] = q * u;
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (int j = 1; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int L = (j - 1) * nx + i, R = j * nx + i, fi = j * nx + i;
            const double hf = vmax(z[L] + h[L], z[R] + h[R]) - vmax(z[L], z[R]);
            const bool wet = valid[L] && valid[R] && hf > c.h_dry;
            hfy[fi] = hf;
            wety[fi] = wet;
            if (conv) {
                const double hfs = wet ? hf : 1.0;
                const double q = qy[fi];
                const double u = q / hfs;
                Fy[fi] = q * u;
            }
        }
    }

    // ---- pass 2: new interior faces
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int k = 1; k < nx; ++k) {
            const int L = j * nx + k - 1, R = L + 1, fi = j * nx1 + k;
            if (!wetx[fi]) { nqx[fi] = 0.0; continue; }
            const double hf = hfx[fi];
            const double etaL = z[L] + h[L], etaR = z[R] + h[R];
            const double S = (etaR - etaL) / c.dx;
            const double q = qx[fi];
            const double qp = (((qy[j * nx + k - 1] + qy[(j + 1) * nx + k - 1]) + qy[j * nx + k])
                               + qy[(j + 1) * nx + k]) * 0.25;
            const double nf = 0.5 * (n[L] + n[R]);
            double Cr = 0.0;
            if (conv) {
                const double F = Fx[fi];
                const double Fw = (k - 1 >= 1 && wetx[fi - 1]) ? Fx[fi - 1] : F;
                const double Fe = (k + 1 <= nx - 1 && wetx[fi + 1]) ? Fx[fi + 1] : F;
                Cr = conv_rc(c, q, hf, F, Fw, Fe);
            }
            nqx[fi] = face_new(c, dt, hf, S, q, qx[fi - 1], qx[fi + 1], qp, nf * nf, Cr);
        }
    }
#pragma omp parallel for schedule(static)
    for (int j = 1; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int L = (j - 1) * nx + i, R = j * nx + i, fi = j * nx + i;
            if (!wety[fi]) { nqy[fi] = 0.0; continue; }
            const double hf = hfy[fi];
            const double etaL = z[L] + h[L], etaR = z[R] + h[R];
            const double S = (etaR - etaL) / c.dx;
            const double q = qy[fi];
            const double qp = (((qx[(j - 1) * nx1 + i] + qx[(j - 1) * nx1 + i + 1]) + qx[j * nx1 + i])
                               + qx[j * nx1 + i + 1]) * 0.25;
            const double nf = 0.5 * (n[L] + n[R]);
            double Cr = 0.0;
            if (conv) {
                const double F = Fy[fi];
                const double Fw = (j - 1 >= 1 && wety[fi - nx]) ? Fy[fi - nx] : F;
                const double Fe = (j + 1 <= ny - 1 && wety[fi + nx]) ? Fy[fi + nx] : F;
                Cr = conv_rc(c, q, hf, F, Fw, Fe);
            }
            nqy[fi] = face_new(c, dt, hf, S, q, qy[fi - nx], qy[fi + nx], qp, nf * nf, Cr);
        }
    }

    // ---- edges (closed: 0; FREE: section 6), from the previous state
    for (int j = 0; j < ny; ++j) {
        nqx[j * nx1] = 0.0;
        nqx[j * nx1 + nx] = 0.0;
    }
    for (int i = 0; i < nx; ++i) {
        nqy[i] = 0.0;
        nqy[ny * nx + i] = 0.0;
    }
    if (c.free_e || c.free_w) {
        for (int side = 0; side < 2; ++side) {
            const bool east = side == 0;
            if (east ? !c.free_e : !c.free_w) continue;
            for (int j = 0; j < ny; ++j) {
                const int ic = east ? nx - 1 : 0, ii = east ? nx - 2 : 1;
                const int cc = j * nx + ic;
                const double etac = z[cc] + h[cc];
                double etain = z[cc];
                if (nx >= 2) {
                    const int ci = j * nx + ii;
                    etain = valid[ci] ? z[ci] + h[ci] : z[cc];
                }
                const int fi = j * nx1 + (east ? nx : 0);
                const double qp = (qy[j * nx + ic] + qy[(j + 1) * nx + ic]) * 0.5;
                nqx[fi] = edge_new(c, dt, h[cc], etac, etain, valid[cc], n[cc] * n[cc], qx[fi], qp,
                                   east ? 1 : -1);
            }
        }
    }
    if (c.free_n || c.free_s) {
        for (int side = 0; side < 2; ++side) {
            const bool south = side == 0;
            if (south ? !c.free_s : !c.free_n) continue;
            for (int i = 0; i < nx; ++i) {
                const int jc = south ? ny - 1 : 0, ji = south ? ny - 2 : 1;
                const int cc = jc * nx + i;
                const double etac = z[cc] + h[cc];
                double etain = z[cc];
                if (ny >= 2) {
                    const int ci = ji * nx + i;
                    etain = valid[ci] ? z[ci] + h[ci] : z[cc];
                }
                const int fi = (south ? ny : 0) * nx + i;
                const double qp = (qx[jc * nx1 + i] + qx[jc * nx1 + i + 1]) * 0.5;
                nqy[fi] = edge_new(c, dt, h[cc], etac, etain, valid[cc], n[cc] * n[cc], qy[fi], qp,
                                   south ? 1 : -1);
            }
        }
    }

    // ---- positivity (section 5)
    const double dtdx2 = dt * c.dx;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int cc = j * nx + i;
            const double qw = nqx[j * nx1 + i], qe = nqx[j * nx1 + i + 1];
            const double qn = nqy[j * nx + i], qs = nqy[(j + 1) * nx + i];
            const double outW = qw < 0 ? -qw : 0.0;
            const double outE = qe > 0 ? qe : 0.0;
            const double outN = qn < 0 ? -qn : 0.0;
            const double outS = qs > 0 ? qs : 0.0;
            const double out = ((outW + outE) + outN) + outS;
            const double V = dtdx2 * out;
            const double A = h[cc] * c.dx * c.dx;
            f[cc] = (valid[cc] && V > A) ? A / V : 1.0;
        }
    }
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int k = 0; k <= nx; ++k) {
            const int fi = j * nx1 + k;
            const double q = nqx[fi];
            const double fL = k >= 1 ? f[j * nx + k - 1] : 1.0;
            const double fR = k <= nx - 1 ? f[j * nx + k] : 1.0;
            nqx[fi] = q * (q > 0 ? fL : fR);
        }
    }
#pragma omp parallel for schedule(static)
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int fi = j * nx + i;
            const double q = nqy[fi];
            const double fN = j >= 1 ? f[(j - 1) * nx + i] : 1.0;
            const double fS = j <= ny - 1 ? f[j * nx + i] : 1.0;
            nqy[fi] = q * (q > 0 ? fN : fS);
        }
    }

    // ---- continuity
    const double dtdx = dt / c.dx;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int cc = j * nx + i;
            const double div = ((nqx[j * nx1 + i + 1] - nqx[j * nx1 + i]) + nqy[(j + 1) * nx + i])
                               - nqy[j * nx + i];
            const double hn = h[cc] - dtdx * div;
            h[cc] = hn > 0 ? hn : 0.0;
        }
    }

    // ---- FREE edge outflow, left to right, sides N, S, E, W
    double sN = 0.0, sS = 0.0, sE = 0.0, sW = 0.0;
    if (c.free_n) for (int i = 0; i < nx; ++i) sN += std::fabs(nqy[i]);
    if (c.free_s) for (int i = 0; i < nx; ++i) sS += std::fabs(nqy[ny * nx + i]);
    if (c.free_e) for (int j = 0; j < ny; ++j) sE += std::fabs(nqx[j * nx1 + nx]);
    if (c.free_w) for (int j = 0; j < ny; ++j) sW += std::fabs(nqx[j * nx1]);
    return ((sN + sS) + sE) + sW;
}

// Update max depth / speed / arrival rasters and the section-9 diagnostics at time t;
// return max(sqrt(g h) + |u|) over wet cells (0 when none is wet). The diagnostics are
// read-only. relx / rely keep each face's max Eq. 60 ratio (-1 = never checked).
// Work: Ux, Uy (ny*nx, the cell's speed normal to x / y faces), rowmax (ny).
double core_observe(const Config* cp, double t, double arr_depth,
                    const double* z, const uint8_t* valid, const double* h,
                    const double* qx, const double* qy,
                    double* hmax, double* vmaxa, double* inittm, double* maxtm,
                    double* frmax, double* relx, double* rely, uint8_t* dropx, uint8_t* dropy,
                    double* tfront, uint8_t* deep, uint8_t* recede,
                    double* Ux, double* Uy, double* rowmax) {
    const Config& c = *cp;
    const int ny = c.ny, nx = c.nx, nx1 = nx + 1;
    const double g = c.g, hv = c.h_vel, hck = c.h_check;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        double rm = 0.0;
        for (int i = 0; i < nx; ++i) {
            const int cc = j * nx + i;
            const double hc = valid[cc] ? h[cc] : 0.0;
            double hW, hE, hN, hS;
            hW = (i == 0) ? hc : vmax(z[cc - 1] + h[cc - 1], z[cc] + h[cc]) - vmax(z[cc - 1], z[cc]);
            hE = (i == nx - 1) ? hc : vmax(z[cc] + h[cc], z[cc + 1] + h[cc + 1]) - vmax(z[cc], z[cc + 1]);
            hN = (j == 0) ? hc : vmax(z[cc - nx] + h[cc - nx], z[cc] + h[cc]) - vmax(z[cc - nx], z[cc]);
            hS = (j == ny - 1) ? hc : vmax(z[cc] + h[cc], z[cc + nx] + h[cc + nx]) - vmax(z[cc], z[cc + nx]);
            const double qW = qx[j * nx1 + i], qE = qx[j * nx1 + i + 1];
            const double qN = qy[j * nx + i], qS = qy[(j + 1) * nx + i];
            const double uW = spd(qW, hW, hv), uE = spd(qE, hE, hv);
            const double uN = spd(qN, hN, hv), uS = spd(qS, hS, hv);
            const double ucx = vmax(uW, uE), ucy = vmax(uN, uS);
            const double um = vmax(ucx, ucy);
            const double vel = std::sqrt(ucx * ucx + ucy * ucy);
            Ux[cc] = ucx;
            Uy[cc] = ucy;
            if (!valid[cc]) continue;
            if (vel > vmaxa[cc]) vmaxa[cc] = vel;
            if (h[cc] > hmax[cc]) { hmax[cc] = h[cc]; maxtm[cc] = t; }
            if (inittm[cc] < 0 && h[cc] > arr_depth) inittm[cc] = t;
            const double frc = vmax(vmax(froude(qW, hW, hv, g), froude(qE, hE, hv, g)),
                                    vmax(froude(qN, hN, hv, g), froude(qS, hS, hv, g)));
            if (h[cc] > hck && frc > frmax[cc]) frmax[cc] = frc;
            if (tfront[cc] < 0 && h[cc] > c.h_dry) tfront[cc] = t;
            if (h[cc] > hck) deep[cc] = 1;
            if (deep[cc] && h[cc] < c.h_dry) recede[cc] = 1;
            if (h[cc] > c.h_dry) {
                const double s = std::sqrt(g * h[cc]) + um;
                if (s > rm) rm = s;
            }
        }
        rowmax[j] = rm;
    }
    // [C19] Sec. 7.2 on interior faces with flow: per-face max relative head change
    // (Eq. 60) and bed drops. Each face belongs to one row, so the writes do not race.
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int k = 1; k < nx; ++k) {
            const int fi = j * nx1 + k;
            const double q = qx[fi];
            if (q == 0) continue;
            const int L = j * nx + k - 1, R = L + 1;
            const int c1 = q > 0 ? L : R, c2 = q > 0 ? R : L;
            const double r = face_check(c, h[c1], z[c1], z[c2], Ux[c1], &dropx[fi]);
            if (r > relx[fi]) relx[fi] = r;
        }
        if (j >= 1) {
            for (int i = 0; i < nx; ++i) {
                const int fi = j * nx + i;
                const double q = qy[fi];
                if (q == 0) continue;
                const int L = (j - 1) * nx + i, R = j * nx + i;
                const int c1 = q > 0 ? L : R, c2 = q > 0 ? R : L;
                const double r = face_check(c, h[c1], z[c1], z[c2], Uy[c1], &dropy[fi]);
                if (r > rely[fi]) rely[fi] = r;
            }
        }
    }
    double m = 0.0;
    for (int j = 0; j < ny; ++j) if (rowmax[j] > m) m = rowmax[j];
    return m;
}

// Left-to-right sum of a (ny, nx) array: each row in order, then the rows in order.
double core_seqsum(int ny, int nx, const double* a, double* rowsum) {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        double s = 0.0;
        for (int i = 0; i < nx; ++i) s += a[j * nx + i];
        rowsum[j] = s;
    }
    double s = 0.0;
    for (int j = 0; j < ny; ++j) s += rowsum[j];
    return s;
}

}  // extern "C"
