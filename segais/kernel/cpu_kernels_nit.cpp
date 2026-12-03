// CPU kernel for NIT (higher-sill default).
// Matches engine_nit_ref.nit_step with path=False
// and face_wetted_area_connected exactly.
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

static double cell_volume(const double* s, int nsub, double eta, double asub) {
    double v = 0.0;
    for (int k = 0; k < nsub; ++k) {
        double d = eta - s[k];
        if (d > 0.0) v += d;
    }
    return v * asub;
}

static double invert_eta(const double* s, int nsub, double V, double asub, double zlo) {
    if (V <= 0.0) return zlo;
    double ztop = s[nsub - 1];
    double Vtop = cell_volume(s, nsub, ztop, asub);
    double cap = static_cast<double>(nsub) * asub;
    if (V >= Vtop)
        return ztop + (V - Vtop) / cap;
    double lo = zlo, hi = ztop;
    for (int it = 0; it < 24; ++it) {
        double mid = 0.5 * (lo + hi);
        double vm = cell_volume(s, nsub, mid, asub);
        if (vm < V) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static double face_area_connected(const double* zmax, int nedge,
                                  double eta_l, double eta_r, double dx_fine) {
    double z_peak = zmax[0];
    for (int k = 1; k < nedge; ++k)
        if (zmax[k] > z_peak) z_peak = zmax[k];
    if (z_peak >= eta_l && z_peak >= eta_r)
        return 0.0;
    double eta_f = std::max(eta_l, eta_r);
    double a = 0.0;
    for (int k = 0; k < nedge; ++k) {
        double d = eta_f - zmax[k];
        if (d > 0.0) a += d;
    }
    return a * dx_fine;
}

extern "C" {

int nit_step_cpu(double* eta, double* qx, double* qy,
                 const double* s_sorted,
                 const double* faces_x, const double* faces_y,
                 const double* n_cell,
                 int ny, int nx, int nsub, int nedge,
                 double dx, double dx_fine, double asub,
                 double dt) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const double* zm = faces_x + ((j * (nx + 1) + (i + 1)) * nedge);
            double a = face_area_connected(zm, nedge,
                                           eta[j * nx + i], eta[j * nx + i + 1],
                                           dx_fine);
            if (a <= 1e-9) { qx[j * (nx + 1) + i + 1] = 0.0; continue; }
            double h = a / dx;
            double slope = (eta[j * nx + i + 1] - eta[j * nx + i]) / dx;
            double q = qx[j * (nx + 1) + i + 1];
            double nf = 0.5 * (n_cell[j * nx + i] + n_cell[j * nx + i + 1]);
            double denom = 1.0 + G * dt * nf * nf * std::fabs(q)
                           / std::pow(std::max(h, 1e-6), 7.0 / 3.0);
            qx[j * (nx + 1) + i + 1] = (q - dt * G * h * slope) / denom;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double* zm = faces_y + (((j + 1) * nx + i) * nedge);
            double a = face_area_connected(zm, nedge,
                                           eta[j * nx + i], eta[(j + 1) * nx + i],
                                           dx_fine);
            if (a <= 1e-9) { qy[(j + 1) * nx + i] = 0.0; continue; }
            double h = a / dx;
            double slope = (eta[(j + 1) * nx + i] - eta[j * nx + i]) / dx;
            double q = qy[(j + 1) * nx + i];
            double nf = 0.5 * (n_cell[j * nx + i] + n_cell[(j + 1) * nx + i]);
            double denom = 1.0 + G * dt * nf * nf * std::fabs(q)
                           / std::pow(std::max(h, 1e-6), 7.0 / 3.0);
            qy[(j + 1) * nx + i] = (q - dt * G * h * slope) / denom;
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
            const double* s = s_sorted + ((j * nx + i) * nsub);
            double V_old = cell_volume(s, nsub, eta[j * nx + i], asub);
            double V_new = std::max(V_old + dV, 0.0);
            eta[j * nx + i] = invert_eta(s, nsub, V_new, asub, s[0]);
        }
    }
    return 0;
}

}
