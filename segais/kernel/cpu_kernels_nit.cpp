// CPU kernel for NIT (higher-sill default).
// Matches engine_nit_ref.nit_step with path=False.
// Called via ctypes. One step per call.

#include <algorithm>
#include <cmath>
#include <cstdint>

static const double G = 9.81;

// Volume from sorted fine elevations (exact table).
static double cell_volume(const double* s, int nsub, double eta, double asub) {
    double v = 0.0;
    for (int k = 0; k < nsub; ++k) {
        double d = eta - s[k];
        if (d > 0.0) v += d;
    }
    return v * asub;
}

// 24-iteration bisection.
static double invert_eta(const double* s, int nsub, double V, double asub,
                         double zlo, double zhi) {
    if (V <= 0.0) return zlo;
    double lo = zlo, hi = zhi;
    for (int it = 0; it < 24; ++it) {
        double mid = 0.5 * (lo + hi);
        double vm = cell_volume(s, nsub, mid, asub);
        if (vm < V) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Higher-sill face area: sum max(eta - zmax, 0) * dx_fine along the edge.
static double face_area(const double* zmax, int nedge, double eta, double dx_fine) {
    double a = 0.0;
    for (int k = 0; k < nedge; ++k) {
        double d = eta - zmax[k];
        if (d > 0.0) a += d;
    }
    return a * dx_fine;
}

extern "C" {

// One higher-sill NIT step.
// eta, qx, qy updated in place.
// s_sorted: (ny*nx, nsub) row-major sorted fine elevations per coarse cell
// faces_x: (ny, nx+1, nedge) higher-sill elevations on x-faces
// faces_y: (ny+1, nx, nedge) higher-sill elevations on y-faces
int nit_step_cpu(double* eta, double* qx, double* qy,
                 const double* s_sorted,
                 const double* faces_x, const double* faces_y,
                 int ny, int nx, int nsub, int nedge,
                 double dx, double dx_fine, double asub,
                 double dt, double n) {
    // x-momentum
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const double* zm = faces_x + ((j * (nx + 1) + (i + 1)) * nedge);
            double a = face_area(zm, nedge, std::max(eta[j*nx+i], eta[j*nx+i+1]), dx_fine);
            if (a <= 1e-9) { qx[j*(nx+1)+i+1] = 0.0; continue; }
            double h = a / dx;
            double slope = (eta[j*nx+i+1] - eta[j*nx+i]) / dx;
            double q = qx[j*(nx+1)+i+1];
            double denom = 1.0 + G * dt * n * n * std::fabs(q) / std::pow(std::max(h, 1e-6), 7.0/3.0);
            qx[j*(nx+1)+i+1] = (q - dt * G * h * slope) / denom;
        }
    }
    // y-momentum
    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double* zm = faces_y + (((j + 1) * nx + i) * nedge);
            double a = face_area(zm, nedge, std::max(eta[j*nx+i], eta[(j+1)*nx+i]), dx_fine);
            if (a <= 1e-9) { qy[(j+1)*nx+i] = 0.0; continue; }
            double h = a / dx;
            double slope = (eta[(j+1)*nx+i] - eta[j*nx+i]) / dx;
            double q = qy[(j+1)*nx+i];
            double denom = 1.0 + G * dt * n * n * std::fabs(q) / std::pow(std::max(h, 1e-6), 7.0/3.0);
            qy[(j+1)*nx+i] = (q - dt * G * h * slope) / denom;
        }
    }
    // continuity
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double qx_l = (i > 0) ? qx[j*(nx+1)+i] : 0.0;
            double qx_r = (i < nx-1) ? qx[j*(nx+1)+i+1] : 0.0;
            double qy_b = (j > 0) ? qy[j*nx+i] : 0.0;
            double qy_t = (j < ny-1) ? qy[(j+1)*nx+i] : 0.0;
            double dV = -dt * ((qx_r - qx_l) + (qy_t - qy_b)) * dx;
            const double* s = s_sorted + ((j * nx + i) * nsub);
            double V_old = cell_volume(s, nsub, eta[j*nx+i], asub);
            double V_new = std::max(V_old + dV, 0.0);
            double zlo = s[0];
            double zhi = s[nsub-1] + 1.0;
            eta[j*nx+i] = invert_eta(s, nsub, V_new, asub, zlo, zhi);
        }
    }
    return 0;
}

}
