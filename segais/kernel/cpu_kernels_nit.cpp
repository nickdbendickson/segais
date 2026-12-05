// CPU kernel for NIT. Matches engine_nit_ref.nit_step with path=False to rounding.
// face_rule: 0 = "subedge" (each sub-edge carries its own depth), 1 = "sill" (face shut
// until a surface tops its highest sub-edge). friction: 0 = "compound" (K = <d^(5/3)>),
// 1 = "mean" (Manning on the mean face depth). See engine_nit_ref.face_discharge.
// OpenMP over rows on the momentum and continuity loops.
//
// Volume inversion is analytic above the highest sub-cell so a depth
// greater than 1 m is not deleted.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double G = 9.81;

// Minimum face depth (m) below which the convective term is switched off, so u = q/h
// cannot blow up on a near-dry face. Mirrors engine_nit_ref.ADV_HMIN exactly.
static const double ADV_HMIN = 0.05;

static double cell_volume(const double* s, int nsub, double eta, double asub) {
    double v = 0.0;
    for (int k = 0; k < nsub; ++k) {
        double d = eta - s[k];
        if (d > 0.0) v += d;
    }
    return v * asub;
}

// Exact inverse of cell_volume. With m sub-cells below the surface the volume is
// asub * (m * eta - sum of their levels), so m is the number of sorted levels whose own
// volume is below V. Same arithmetic, in the same order, as nit_tables.invert_eta.
static double invert_eta(const double* s, int nsub, double V, double asub, double zlo) {
    if (V <= 0.0) return zlo;
    int m = 1;
    double c = s[0];
    while (m < nsub) {
        if (asub * (static_cast<double>(m) * s[m] - c) >= V) break;
        c += s[m];
        ++m;
    }
    return (V / asub + c) / static_cast<double>(m);
}

// Face rule "slope" (code 2): the face level is the higher surface lowered by half the
// fall of the mean bed from the upstream cell to the downstream one, but never below the
// mean of the two surfaces, and never raised (engine_nit_ref / nit_connectivity.face_drop).
// A level-pool cell on a slope is level at its own mean; at its downstream face the real
// surface is lower by about half the cell's fall.
static inline double face_drop(double eta_l, double eta_r, double zm_l, double zm_r) {
    double d = eta_l >= eta_r ? 0.5 * (zm_l - zm_r) : 0.5 * (zm_r - zm_l);
    double cap = 0.5 * std::fabs(eta_l - eta_r);
    if (d > cap) d = cap;
    return d > 0.0 ? d : 0.0;
}

// Face rules "strip" (3) and "strip_lin" (4): conveyance from the fine pixels between the
// two cell centres, not only the pixels on the face line (after van Ormondt et al. 2025,
// GMD 18:843, whose subgrid tables cover the box from cell centre to cell centre). The box
// is split at the face into the upstream half and the downstream half; each half and the
// face line itself give a mean depth h and a mean depth^(5/3) k, and the face takes the
// piece with the smallest k (the bottleneck). "strip" holds the higher surface over the
// whole box; "strip_lin" lets the surface fall linearly from one cell centre to the other.
// blk_l / blk_r are the r x r fine blocks of the two cells ([row][col]); axis 0 = x face
// (flow along columns), 1 = y face (flow along rows). Returns false when the face is dry.
static bool strip_hk(const double* zf, int nedge, const double* blk_l, const double* blk_r,
                     int r, int axis, double eta_l, double eta_r, int lin,
                     double* h_out, double* k_out) {
    double eta_u = std::max(eta_l, eta_r);
    double a = 0.0, b = 0.0;
    for (int e = 0; e < nedge; ++e) {
        double d = eta_u - zf[e];
        if (d > 0.0) { a += d; b += std::pow(d, 5.0 / 3.0); }
    }
    double h = a / nedge, k = b / nedge;
    if (!(k > 0.0)) return false;
    double half = 0.5 * r;
    for (int side = 0; side < 2; ++side) {
        const double* blk = side == 0 ? blk_l : blk_r;
        double sa = 0.0, sb = 0.0;
        int cnt = 0;
        for (int c = 0; c < r; ++c) {
            double p = c + 0.5;                       // pixel centre along the flow
            if (side == 0 ? (p < half) : (p > half)) continue;
            double tpos = side == 0 ? (p - half) / r : (half + p) / r;
            double lev = lin ? eta_l + (eta_r - eta_l) * tpos : eta_u;
            for (int l = 0; l < r; ++l) {
                double z = axis == 0 ? blk[l * r + c] : blk[c * r + l];
                double d = lev - z;
                if (d > 0.0) { sa += d; sb += std::pow(d, 5.0 / 3.0); }
                ++cnt;
            }
        }
        if (cnt == 0) continue;
        double kk = sb / cnt;
        if (kk < k) { k = kk; h = sa / cnt; }
    }
    if (!(k > 0.0) || !(h > 0.0)) return false;
    *h_out = h;
    *k_out = k;
    return true;
}

// Sum of sub-edge depths and of depth^(5/3) over one face; false if the face is dry.
// *nwet counts the wet sub-edges. For the strip rules (face_rule >= 3) the sums are the
// bottleneck mean depth and mean depth^(5/3) scaled back to the face width (sd = h*nedge,
// sd53 = k*nedge), so the rest of face_q (friction, advection, froude cap) is unchanged.
static bool face_sums(const double* zf, int nedge, double eta_l, double eta_r, int face_rule,
                      double drop, double* sd, double* sd53, int* nwet = nullptr,
                      const double* blk_l = nullptr, const double* blk_r = nullptr,
                      int r = 0, int axis = 0) {
    if (face_rule >= 3) {
        double h = 0.0, k = 0.0;
        if (!strip_hk(zf, nedge, blk_l, blk_r, r, axis, eta_l, eta_r, face_rule == 4, &h, &k))
            return false;
        *sd = h * nedge;
        *sd53 = k * nedge;
        if (nwet) *nwet = nedge;
        return true;
    }
    if (face_rule == 1) {
        double z_peak = zf[0];
        for (int k = 1; k < nedge; ++k)
            if (zf[k] > z_peak) z_peak = zf[k];
        if (z_peak >= eta_l && z_peak >= eta_r) return false;
    }
    double eta_f = std::max(eta_l, eta_r) - (face_rule == 2 ? drop : 0.0);
    double a = 0.0, b = 0.0;
    int w = 0;
    for (int k = 0; k < nedge; ++k) {
        double d = eta_f - zf[k];
        if (d > 0.0) {
            a += d;
            ++w;
            b += std::pow(d, 5.0 / 3.0);
        }
    }
    *sd = a;
    *sd53 = b;
    if (nwet) *nwet = w;
    return true;
}

// engine_nit_ref.face_discharge (+ the optional convective term, engine_nit_ref._adv_term).
// q_up / q_dn are the OLD discharges at the neighbour faces one step up/down-stream (the
// caller snapshots them before the in-place momentum sweep); the upstream one is picked by
// the sign of q. advection == 0 reproduces the plain local-inertial face bit-for-bit.
static double face_q(const double* zf, int nedge, double eta_l, double eta_r, double q,
                     double nf, double dt, double dx, double dx_fine, int face_rule,
                     int friction, double drop, double froude_max = 0.0,
                     double q_up = 0.0, double q_dn = 0.0, int advection = 0,
                     const double* blk_l = nullptr, const double* blk_r = nullptr,
                     int r = 0, int axis = 0) {
    double sd = 0.0, sd53 = 0.0;
    int nwet = 0;
    if (!face_sums(zf, nedge, eta_l, eta_r, face_rule, drop, &sd, &sd53, &nwet,
                   blk_l, blk_r, r, axis)) return 0.0;
    double a = sd * dx_fine;
    if (a <= 1e-9) return 0.0;
    double h = a / dx;
    double slope = (eta_r - eta_l) / dx;
    double fric;
    if (friction == 0) {
        double k = std::max(sd53 * dx_fine / dx, 1e-10);
        fric = G * dt * nf * nf * std::fabs(q) * h / (k * k);
    } else {
        fric = G * dt * nf * nf * std::fabs(q) / std::pow(std::max(h, 1e-6), 7.0 / 3.0);
    }
    double adv = 0.0;
    if (advection && h > ADV_HMIN) {
        double u = q / h;
        double q_nb = (q >= 0.0) ? q_up : q_dn;
        adv = u * (q - q_nb) / dx;
    }
    double qn = (q - dt * G * h * slope - dt * adv) / (1.0 + fric);
    if (froude_max > 0.0) {
        double qcap = froude_max * h * std::sqrt(G * a / (nwet * dx_fine));
        if (std::fabs(qn) > qcap) qn = qn > 0.0 ? qcap : -qcap;
    }
    return qn;
}

extern "C" {

int nit_step_cpu(double* eta, double* qx, double* qy,
                 const double* s_sorted,
                 const double* faces_x, const double* faces_y,
                 const double* n_cell, const double* zbed, const double* zmean,
                 const double* fxmin, const double* fymin,
                 int ny, int nx, int nsub, int nedge,
                 double dx, double dx_fine, double asub,
                 double dt, int face_rule, int friction,
                 double froude_max, int advection,
                 const double* blocks, int r) {
    // Dry skips, all exact (the full computation gives the same bits):
    //  - a face whose higher surface is at or below its lowest sub-edge has no wet
    //    sub-edge, so face_q returns 0 under either face rule;
    //  - a cell with no outflow keeps limiter factor 1 (its volume is not needed);
    //  - a cell at or below its lowest sub-cell with no net flux ends at that level.
    // fxmin / fymin are the lowest sub-edge of each face (nit_backend caches them).
    // The convective term reads the two neighbour faces' OLD discharges. The momentum
    // sweep writes qx/qy in place, so snapshot them first; the plain scheme needs no copy.
    std::vector<double> qx_old, qy_old;
    if (advection) {
        qx_old.assign(qx, qx + static_cast<size_t>(ny) * (nx + 1));
        qy_old.assign(qy, qy + static_cast<size_t>(ny + 1) * nx);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const double* zf = faces_x + ((j * (nx + 1) + (i + 1)) * nedge);
            double& q = qx[j * (nx + 1) + i + 1];
            if (std::max(eta[j * nx + i], eta[j * nx + i + 1]) <= fxmin[j * (nx + 1) + i + 1]) {
                q = 0.0;
                continue;
            }
            double nf = 0.5 * (n_cell[j * nx + i] + n_cell[j * nx + i + 1]);
            double drop = face_drop(eta[j * nx + i], eta[j * nx + i + 1], zmean[j * nx + i],
                                    zmean[j * nx + i + 1]);
            double q_up = advection ? qx_old[j * (nx + 1) + i] : 0.0;
            double q_dn = advection ? qx_old[j * (nx + 1) + i + 2] : 0.0;
            const double* bl = face_rule >= 3 ? blocks + (size_t)(j * nx + i) * r * r : nullptr;
            const double* br = face_rule >= 3 ? blocks + (size_t)(j * nx + i + 1) * r * r : nullptr;
            q = face_q(zf, nedge, eta[j * nx + i], eta[j * nx + i + 1], q, nf, dt, dx, dx_fine,
                       face_rule, friction, drop, froude_max, q_up, q_dn, advection, bl, br, r, 0);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double* zf = faces_y + (((j + 1) * nx + i) * nedge);
            double& q = qy[(j + 1) * nx + i];
            if (std::max(eta[j * nx + i], eta[(j + 1) * nx + i]) <= fymin[(j + 1) * nx + i]) {
                q = 0.0;
                continue;
            }
            double nf = 0.5 * (n_cell[j * nx + i] + n_cell[(j + 1) * nx + i]);
            double drop = face_drop(eta[j * nx + i], eta[(j + 1) * nx + i], zmean[j * nx + i],
                                    zmean[(j + 1) * nx + i]);
            double q_up = advection ? qy_old[j * nx + i] : 0.0;
            double q_dn = advection ? qy_old[(j + 2) * nx + i] : 0.0;
            const double* bl = face_rule >= 3 ? blocks + (size_t)(j * nx + i) * r * r : nullptr;
            const double* br = face_rule >= 3 ? blocks + (size_t)((j + 1) * nx + i) * r * r : nullptr;
            q = face_q(zf, nedge, eta[j * nx + i], eta[(j + 1) * nx + i], q, nf, dt, dx, dx_fine,
                       face_rule, friction, drop, froude_max, q_up, q_dn, advection, bl, br, r, 1);
        }
    }
    // Positivity (engine_nit_ref.limit_outflow): a cell cannot send more water than it
    // holds, so each face takes its donor cell's factor. Without it the clamp below
    // created water on draining fronts.
    std::vector<double> fac(static_cast<size_t>(ny) * nx, 1.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double out = 0.0;
            if (i < nx - 1) out += std::max(qx[j * (nx + 1) + i + 1], 0.0);
            if (i > 0) out += std::max(-qx[j * (nx + 1) + i], 0.0);
            if (j < ny - 1) out += std::max(qy[(j + 1) * nx + i], 0.0);
            if (j > 0) out += std::max(-qy[j * nx + i], 0.0);
            if (!(out > 0.0)) continue;
            double need = out * dt * dx;
            const double* s = s_sorted + ((j * nx + i) * nsub);
            double V = cell_volume(s, nsub, eta[j * nx + i], asub);
            if (need > V) fac[j * nx + i] = V / need;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            double& q = qx[j * (nx + 1) + i + 1];
            q *= (q > 0.0) ? fac[j * nx + i] : fac[j * nx + i + 1];
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx; ++i) {
            double& q = qy[(j + 1) * nx + i];
            q *= (q > 0.0) ? fac[j * nx + i] : fac[(j + 1) * nx + i];
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double qx_l = (i > 0) ? qx[j * (nx + 1) + i] : 0.0;
            double qx_r = (i < nx - 1) ? qx[j * (nx + 1) + i + 1] : 0.0;
            double qy_b = (j > 0) ? qy[j * nx + i] : 0.0;
            double qy_t = (j < ny - 1) ? qy[(j + 1) * nx + i] : 0.0;
            double dV = -dt * ((qx_r - qx_l) + (qy_t - qy_b)) * dx;
            if (dV == 0.0 && eta[j * nx + i] <= zbed[j * nx + i]) {
                eta[j * nx + i] = zbed[j * nx + i];
                continue;
            }
            const double* s = s_sorted + ((j * nx + i) * nsub);
            double V_old = cell_volume(s, nsub, eta[j * nx + i], asub);
            double V_new = std::max(V_old + dV, 0.0);
            eta[j * nx + i] = invert_eta(s, nsub, V_new, asub, s[0]);
        }
    }
    return 0;
}

}

// engine_nit_ref.cell_speed and storage_rate in one pass over the interior faces.
// vcell (ny*nx) gets each cell's speed (hypot of its faster x and faster y face speed,
// |q| / min(h, h_cap) on faces with h >= h_vel); the return value is the largest
// sqrt(g h / A_store) over faces with h > h_dry (see storage_rate).
static double face_h(const double* zf, int nedge, double eta_l, double eta_r, int face_rule,
                     double drop, double dx, double dx_fine,
                     const double* blk_l = nullptr, const double* blk_r = nullptr,
                     int r = 0, int axis = 0) {
    if (face_rule >= 3) {
        double h = 0.0, k = 0.0;
        if (!strip_hk(zf, nedge, blk_l, blk_r, r, axis, eta_l, eta_r, face_rule == 4, &h, &k))
            return 0.0;
        return h;   // strip_hk's h is already the mean depth (= a*dx_fine/dx on the face line)
    }
    if (face_rule == 1) {
        double z_peak = zf[0];
        for (int k = 1; k < nedge; ++k)
            if (zf[k] > z_peak) z_peak = zf[k];
        if (z_peak >= eta_l && z_peak >= eta_r) return 0.0;
    }
    double eta_f = std::max(eta_l, eta_r) - (face_rule == 2 ? drop : 0.0);
    double a = 0.0;
    for (int k = 0; k < nedge; ++k) {
        double d = eta_f - zf[k];
        if (d > 0.0) a += d;
    }
    return a * dx_fine / dx;
}

static double wet_area(const double* s, int nsub, double eta, double asub) {
    int c = 0;
    for (int k = 0; k < nsub; ++k) {
        if (s[k] < eta) ++c; else break;           // sorted
    }
    return c * asub;
}

extern "C" double nit_speed_cpu(const double* eta, const double* qx, const double* qy,
                                const double* s_sorted, const double* faces_x,
                                const double* faces_y, const double* fxmin,
                                const double* fymin, const double* zmean, int ny, int nx,
                                int nsub, int nedge,
                                double dx, double dx_fine, double asub, int face_rule,
                                double h_vel, double h_cap, double h_dry, double* vcell,
                                const double* blocks, int r) {
    // a face at or below its lowest sub-edge has h = 0 and adds nothing: skipped
    std::vector<double> vx(static_cast<size_t>(ny) * nx, 0.0), vy(static_cast<size_t>(ny) * nx, 0.0);
    double best = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:best)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const double* zf = faces_x + ((j * (nx + 1) + (i + 1)) * nedge);
            double el = eta[j * nx + i], er = eta[j * nx + i + 1];
            if (std::max(el, er) <= fxmin[j * (nx + 1) + i + 1]) continue;
            const double* bl = face_rule >= 3 ? blocks + (size_t)(j * nx + i) * r * r : nullptr;
            const double* br = face_rule >= 3 ? blocks + (size_t)(j * nx + i + 1) * r * r : nullptr;
            double h = face_h(zf, nedge, el, er, face_rule,
                              face_drop(el, er, zmean[j * nx + i], zmean[j * nx + i + 1]), dx, dx_fine,
                              bl, br, r, 0);
            if (h >= h_vel) {
                double v = std::fabs(qx[j * (nx + 1) + i + 1]) / std::min(h, h_cap);
                vx[j * nx + i] = std::max(vx[j * nx + i], v);
                vx[j * nx + i + 1] = std::max(vx[j * nx + i + 1], v);
            }
            if (h > h_dry) {
                double ef = std::max(el, er);
                double al = wet_area(s_sorted + (j * nx + i) * nsub, nsub, ef, asub);
                double ar = wet_area(s_sorted + (j * nx + i + 1) * nsub, nsub, ef, asub);
                double a = std::max(std::min(al, ar), asub);
                double r = std::sqrt(G * std::min(h, h_cap) / a);
                if (r > best) best = r;
            }
        }
    }
    // y faces: a row pair per iteration; each thread owns row j's upper face, so the
    // writes to vy[j] and vy[j + 1] are split into two passes to avoid a race.
    std::vector<double> vface(static_cast<size_t>(ny > 0 ? ny - 1 : 0) * nx, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:best)
#endif
    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double* zf = faces_y + (((j + 1) * nx + i) * nedge);
            double el = eta[j * nx + i], er = eta[(j + 1) * nx + i];
            if (std::max(el, er) <= fymin[(j + 1) * nx + i]) continue;
            const double* bl = face_rule >= 3 ? blocks + (size_t)(j * nx + i) * r * r : nullptr;
            const double* br = face_rule >= 3 ? blocks + (size_t)((j + 1) * nx + i) * r * r : nullptr;
            double h = face_h(zf, nedge, el, er, face_rule,
                              face_drop(el, er, zmean[j * nx + i], zmean[(j + 1) * nx + i]), dx, dx_fine,
                              bl, br, r, 1);
            if (h >= h_vel)
                vface[j * nx + i] = std::fabs(qy[(j + 1) * nx + i]) / std::min(h, h_cap);
            if (h > h_dry) {
                double ef = std::max(el, er);
                double al = wet_area(s_sorted + (j * nx + i) * nsub, nsub, ef, asub);
                double ar = wet_area(s_sorted + ((j + 1) * nx + i) * nsub, nsub, ef, asub);
                double a = std::max(std::min(al, ar), asub);
                double r = std::sqrt(G * std::min(h, h_cap) / a);
                if (r > best) best = r;
            }
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double v = 0.0;
            if (j > 0) v = std::max(v, vface[(j - 1) * nx + i]);
            if (j < ny - 1) v = std::max(v, vface[j * nx + i]);
            vcell[j * nx + i] = std::hypot(vx[j * nx + i], v);
        }
    }
    return best;
}

// Per-step bookkeeping of the run loop, in one pass: depth above the lowest sub-cell,
// maximum depth and its time, arrival time (first depth above arr_depth), maximum
// cell speed. Same rules as the NumPy loop in segais.cli. Returns the largest depth
// (for the next step's gravity-wave limit); *vmax_out gets the largest cell speed.
extern "C" double nit_track_cpu(const double* eta, const double* zbed, const double* vcell,
                                long ncell, double t, double arr_depth, double* h,
                                double* h_max, double* t_max, double* t_arr,
                                double* vel_max, double* vmax_out) {
    double hbig = 0.0, vbig = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:hbig, vbig)
#endif
    for (long k = 0; k < ncell; ++k) {
        double d = std::max(eta[k] - zbed[k], 0.0);
        h[k] = d;
        if (d > h_max[k]) { h_max[k] = d; t_max[k] = t; }
        if (t_arr[k] < 0.0 && d > arr_depth) t_arr[k] = t;
        double v = vcell[k];
        if (v > vel_max[k]) vel_max[k] = v;
        if (d > hbig) hbig = d;
        if (v > vbig) vbig = v;
    }
    *vmax_out = vbig;
    return hbig;
}
