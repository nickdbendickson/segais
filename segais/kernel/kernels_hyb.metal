// Boann HYB kernels: the Froude-switched local-inertial / convective scheme of engine_hyb.py,
// one GPU thread per cell or face (and one per grid row for the time-step reduction).
//
// Compiled two ways, like kernels.metal and kernels_fv.metal: by Metal at run time on a Mac, and
// as C++ with mf_shim.h (cpu_kernels_hyb.cpp, cpu_kernels_hyb_f32.cpp) everywhere else. So: plain
// functions, B(i)/GID for the Metal attributes, metal:: math names <cmath> also has.
//
// Precision. hreal is float on the GPU (Metal has no double) and double in the CPU build, so the
// CPU build follows the NumPy reference (engine_hyb._step, float64) to rounding. HYB_F32 makes the
// CPU build float as well: the GPU's arithmetic, on a computer without one (tests).
//
// No atomics. Every reduction (the CFL speed, the boundary outflow, the inflow) is a fixed-order
// loop: one thread per row for the CFL speed (k_rows_hyb), then one thread (k_begin_hyb,
// k_end_hyb). So the multi-core CPU build is bit-identical to the one-core build.
//
// One step, in this order (backends.HYB plan; cpu_kernels_hyb.cpp runs the same order):
//   k_rows_hyb   (1 x ny)          per-row max CFL speed and any-wet flag, from h, qx, qy
//   k_begin_hyb  (1)               dt (CFL, dt_max, the events, the inflow bounds); physical inflow
//   k_faces_hyb  (nx+1 x ny+1)     qxn / qyn: interior faces and FREE edges, from h, qx, qy
//   k_scale_hyb  (nx x ny)         positivity scale of each cell's outgoing faces
//   k_limit_hyb  (nx+1 x ny+1)     scale the faces; the published face speed from the old h
//   k_cont_hyb   (nx x ny)         h = max(0, h - dt div q)
//   k_end_hyb    (1)               FREE-edge outflow, LISFLOOD-order inflow, t += dt
//   k_record_hyb (nx+1 x ny+1)     qx = qxn, qy = qyn; peaks, arrival, time of peak
//
// The time step (Boann 8.4.0). Velocity in the CFL is discharge over depth only where the depth
// is more than vel_min (1 cm, deckio.VEL_MIN_DEPTH_M, the floor of the published face speed):
// a cell's |u|+|v| and its faster face over the cell depth, and each interior face's |q| over its
// own flow depth. Below that a cell carries no velocity in the CFL and only its sqrt(g h) counts.
// Before, a 1e-4 m fringe cell beside a 1 m deep one turned a 0.03 m2/s face into "200 m/s" and
// cut dt from ~3 s to ~0.1 s (ND00199 Absaraka, 9.1 h). Params.cfl_legacy = 1 keeps the old rule
// (q over max(h, 1e-4 m) on every wet cell), for comparisons only.

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
#endif

#if defined(MF_CPU) && !defined(HYB_F32)
typedef double hreal;
#define HR(x) x
#define HYB_HYPOT(a, b) std::hypot((a), (b))
#else
typedef float hreal;
#define HR(x) x##f
#if defined(MF_CPU)
#define HYB_HYPOT(a, b) std::hypot((a), (b))
#else
#define HYB_HYPOT(a, b) sqrt((a) * (a) + (b) * (b))
#endif
#endif

// edges in Params.free_mask (the same bits as kernels.metal)
#define MF_N 1u
#define MF_S 2u
#define MF_E 4u
#define MF_W 8u

// words of the state buffer st (hreal)
#define HS_T 0        // time since the batch started (s)
#define HS_DT 1       // this step's dt; 0 = the batch has reached its stop time
#define HS_VIN 2      // volume the sources added in this batch (m3)
#define HS_VOUT 3     // volume out through the FREE edges in this batch (m3)
#define HS_STEPS 4    // steps taken in this batch
#define HS_MINDT 5    // shortest dt of this batch
#define HS_LASTDT 6   // dt of the last step
#define HS_QIN 7      // inflow of the last step (m3/s)
#define HS_QOUT 8     // outflow of the last step (m3/s)
#define HS_STOP 9     // 1 = stopped on dt <= 0 (the NumPy loop's break)
#define HS_CFLMIN 10  // shortest CFL step of this batch (min(cfl dx / speed, dt_max), before the
                      // end, event and inflow clips; diagnostics only)
#define HS_WORDS 16

// The wet window (r0, c0, wr, wc): the rows / columns the step runs. Outside it every cell is dry
// (h = 0) and every face carries 0, which one step cannot change more than one cell from water,
// so the host's window (every cell holding water or touching a flowing face, and the sources,
// grown by more cells than the batch has steps) gives the full grid's numbers bit for bit.
struct Params {
    uint nx, ny, n_src, free_mask, fric2d, physical, cfl_legacy, r0, c0, wr, wc, pad0;
    hreal dx, dy, g, h_dry, vel_min, dry_m, maxh, theta, fr_low, fr_high, cfl, dt_max;
    hreal p73;        // 7/3
    hreal p13;        // 1/3
    hreal arr_thresh; // arrival depth (max(inittm_depth, h_dry))
    hreal t0;         // absolute time at the batch start (s)
    hreal rem_sim;    // sim_time - t0
    hreal rem_snap;   // next snapshot - t0 (huge = none)
    hreal rem_mass;   // next mass line - t0 (huge = none)
};

#define HYB_ARGS \
    device const hreal* z B(0), \
    device const hreal* nman B(1), \
    device hreal* h B(2), \
    device hreal* qx B(3), \
    device hreal* qy B(4), \
    device hreal* qxn B(5), \
    device hreal* qyn B(6), \
    device hreal* vxf B(7), \
    device hreal* vyf B(8), \
    device hreal* scl B(9), \
    device const uchar* ok B(10), \
    device hreal* hmax B(11), \
    device hreal* tmax B(12), \
    device hreal* arr B(13), \
    device hreal* vmax B(14), \
    device hreal* hvmax B(15), \
    device hreal* rowr B(16), \
    device const uint* s_cell B(17), \
    device const uint* ser_off B(18), \
    device const hreal* ser_t B(19), \
    device const hreal* ser_q B(20), \
    device hreal* st B(21), \
    constant Params& p B(22), \
    uint2 gid GID

// ---------------------------------------------------------------------------------------------
// helpers

inline hreal hyb_eta(device const hreal* z, device const hreal* h, device const uchar* ok, uint c) {
    return ok[c] != 0 ? z[c] + h[c] : z[c];
}

// flow depth of the x face between cells (j, c-1) and (j, c), 1 <= c <= nx-1
inline hreal hyb_hfx(device const hreal* z, device const hreal* h, device const uchar* ok,
                     constant Params& p, uint j, uint c) {
    uint l = j * p.nx + c - 1u, r = l + 1u;
    if (ok[l] == 0 || ok[r] == 0) {
        return HR(0.0);
    }
    return fmax(hyb_eta(z, h, ok, l), hyb_eta(z, h, ok, r)) - fmax(z[l], z[r]);
}

// flow depth of the y face between cells (r-1, i) and (r, i), 1 <= r <= ny-1
inline hreal hyb_hfy(device const hreal* z, device const hreal* h, device const uchar* ok,
                     constant Params& p, uint r, uint i) {
    uint a = (r - 1u) * p.nx + i, b = a + p.nx;
    if (ok[a] == 0 || ok[b] == 0) {
        return HR(0.0);
    }
    return fmax(hyb_eta(z, h, ok, a), hyb_eta(z, h, ok, b)) - fmax(z[a], z[b]);
}

// the four y discharges around x face (j, c), as engine_hyb: (j, c-1) + (j+1, c-1) + (j, c) + (j+1, c)
inline hreal hyb_qy_avg(device const hreal* qy, constant Params& p, uint j, uint c) {
    uint nx = p.nx;
    return HR(0.25) * (qy[j * nx + c - 1u] + qy[(j + 1u) * nx + c - 1u] + qy[j * nx + c]
                       + qy[(j + 1u) * nx + c]);
}

// the four x discharges around y face (r, i): (r-1, i) + (r-1, i+1) + (r, i) + (r, i+1)
inline hreal hyb_qx_avg(device const hreal* qx, constant Params& p, uint r, uint i) {
    uint w = p.nx + 1u;
    return HR(0.25) * (qx[(r - 1u) * w + i] + qx[(r - 1u) * w + i + 1u] + qx[r * w + i]
                       + qx[r * w + i + 1u]);
}

// (u, v) of an interior x face: q / max(hf, h_dry) where hf > h_dry, else 0
inline void hyb_uv_x(device const hreal* z, device const hreal* h, device const uchar* ok,
                     device const hreal* qx, device const hreal* qy, constant Params& p,
                     uint j, uint c, thread hreal& u, thread hreal& v) {
    hreal hf = hyb_hfx(z, h, ok, p, j, c);
    if (hf > p.h_dry) {
        hreal hs = fmax(hf, p.h_dry);
        u = qx[j * (p.nx + 1u) + c] / hs;
        v = hyb_qy_avg(qy, p, j, c) / hs;
    } else {
        u = HR(0.0);
        v = HR(0.0);
    }
}

inline void hyb_uv_y(device const hreal* z, device const hreal* h, device const uchar* ok,
                     device const hreal* qx, device const hreal* qy, constant Params& p,
                     uint r, uint i, thread hreal& u, thread hreal& v) {
    hreal hf = hyb_hfy(z, h, ok, p, r, i);
    if (hf > p.h_dry) {
        hreal hs = fmax(hf, p.h_dry);
        v = qy[r * p.nx + i] / hs;
        u = hyb_qx_avg(qx, p, r, i) / hs;
    } else {
        u = HR(0.0);
        v = HR(0.0);
    }
}

// engine_hyb._face_q: semi-implicit local-inertial update with the optional convective term
inline hreal hyb_face_q(hreal q, hreal hf, hreal q_tilde, hreal adv, hreal slope, hreal n_face,
                        hreal qmag, hreal dt, hreal adv_c, constant Params& p) {
    if (hf <= p.h_dry) {
        return HR(0.0);
    }
    hreal hf_m = fmin(fmax(hf, HR(0.0)), p.maxh);
    hreal hf_s = fmax(hf_m, p.h_dry);
    hreal denom = HR(1.0) + p.g * dt * (n_face * n_face) * qmag / pow(hf_s, p.p73) + dt * adv_c;
    hreal push = dt * (adv + p.g * hf_m * slope);
    hreal q_c = (q_tilde - push) / denom;
    hreal q_plain = (q - push) / denom;
    return q_c * slope > HR(0.0) ? q_plain : q_c;
}

// engine_hyb._free_out: outward (positive) discharge on a FREE edge
inline hreal hyb_free_out(hreal q0, hreal hc, hreal etac, hreal etain, hreal nc, bool okc,
                          hreal dist, hreal dt, constant Params& p) {
    if (!(hc > p.dry_m) || !okc) {
        return HR(0.0);
    }
    q0 = fabs(q0);
    hreal hs = fmin(hc, p.maxh);
    return (q0 + p.g * dt * hs * fabs(etac - etain) / dist)
           / (HR(1.0) + p.g * dt * (nc * nc) * q0 / pow(hs, p.p73));
}

// engine_hyb._face_speed: q over the flow depth (capped at maxh); 0 under vel_min
inline hreal hyb_face_speed(hreal q, hreal hf, constant Params& p) {
    hreal hc = fmin(hf, p.maxh);
    return (q != HR(0.0) && hc > p.vel_min) ? q / hc : HR(0.0);
}

// np.interp(tt, ts, vals): the end values held outside the series
inline hreal hyb_series(uint k, hreal tt, device const uint* ser_off, device const hreal* ser_t,
                        device const hreal* ser_q) {
    uint a = ser_off[k], b = ser_off[k + 1u];
    if (b <= a) {
        return HR(0.0);
    }
    if (tt <= ser_t[a]) {
        return ser_q[a];
    }
    if (tt >= ser_t[b - 1u]) {
        return ser_q[b - 1u];
    }
    uint lo = a, hi = b - 1u;      // ser_t[lo] < tt < ser_t[hi]
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (ser_t[mid] <= tt) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hreal slope = (ser_q[lo + 1u] - ser_q[lo]) / (ser_t[lo + 1u] - ser_t[lo]);
    return slope * (tt - ser_t[lo]) + ser_q[lo];
}

inline bool hyb_free(constant Params& p, uint edge) {
    return (p.free_mask & edge) != 0u;
}

// the sources, in deck order (engine_hyb add_sources); returns the inflow in m3/s
inline hreal hyb_add_sources(device hreal* h, device const uint* s_cell, device const uint* ser_off,
                             device const hreal* ser_t, device const hreal* ser_q,
                             device hreal* st, constant Params& p, hreal tt, hreal dt) {
    hreal q_now = HR(0.0);
    hreal cell = p.dx * p.dy;
    for (uint k = 0; k < p.n_src; ++k) {
        uint c = s_cell[k];
        hreal q = hyb_series(k, tt, ser_off, ser_t, ser_q);
        hreal dh = q * dt / p.dy;
        if (h[c] + dh < HR(0.0)) {
            dh = -h[c];
        }
        h[c] += dh;
        hreal taken = dh * cell;
        st[HS_VIN] += taken;
        if (dt > HR(0.0)) {
            q_now += taken / dt;
        }
    }
    return q_now;
}

// ---------------------------------------------------------------------------------------------
// kernels

// one thread per row j: the row's largest CFL speed (rowr[2j]) and whether it holds a wet cell
// (rowr[2j+1]). Interior x faces (j, 1..nx-1) and the y faces (j, i) above row j (j >= 1) belong
// to row j.
kernel void k_rows_hyb(HYB_ARGS) {
    if (gid.x != 0u || gid.y >= p.wr) {
        return;
    }
    uint j = p.r0 + gid.y;
    uint i0 = p.c0, i1 = p.c0 + p.wc;
    if (st[HS_DT] < HR(0.0)) {
        return;
    }
    uint nx = p.nx, w = nx + 1u;
    hreal smax = HR(0.0);
    hreal anywet = HR(0.0);
    for (uint i = i0; i < i1; ++i) {
        uint c = j * nx + i;
        hreal hc = h[c];
        if (ok[c] == 0 || !(hc > p.h_dry)) {
            continue;
        }
        anywet = HR(1.0);
        hreal qw = qx[j * w + i], qe = qx[j * w + i + 1u];
        hreal qn = qy[j * nx + i], qs = qy[(j + 1u) * nx + i];
        hreal s = HR(0.0);
        if (p.cfl_legacy != 0u || hc > p.vel_min) {
            hreal hd = p.cfl_legacy != 0u ? fmax(hc, p.h_dry) : hc;
            hreal u = HR(0.5) * (qw + qe) / hd;
            hreal v = HR(0.5) * (qn + qs) / hd;
            hreal uf = fmax(fabs(qw), fabs(qe)) / hd;
            hreal vf = fmax(fabs(qn), fabs(qs)) / hd;
            s = fmax(fabs(u) + fabs(v), fmax(uf, vf));
        }
        smax = fmax(smax, s + sqrt(p.g * hc));
    }
    if (p.cfl_legacy == 0u) {
        uint f0 = i0 > 1u ? i0 : 1u, f1 = i1 < nx - 1u ? i1 : nx - 1u;
        for (uint c = f0; c <= f1 && c < nx; ++c) {
            hreal hf = fmin(hyb_hfx(z, h, ok, p, j, c), p.maxh);
            if (hf > p.vel_min) {
                smax = fmax(smax, fabs(qx[j * w + c]) / hf + sqrt(p.g * hf));
            }
        }
        if (j >= 1u) {
            for (uint i = i0; i < i1; ++i) {
                hreal hf = fmin(hyb_hfy(z, h, ok, p, j, i), p.maxh);
                if (hf > p.vel_min) {
                    smax = fmax(smax, fabs(qy[j * nx + i]) / hf + sqrt(p.g * hf));
                }
            }
        }
    }
    rowr[2u * j] = smax;
    rowr[2u * j + 1u] = anywet;
}

kernel void k_begin_hyb(HYB_ARGS) {
    if (gid.x != 0u || gid.y != 0u) {
        return;
    }
    if (st[HS_DT] < HR(0.0)) {
        return;
    }
    hreal t = st[HS_T];
    // the stop tests of the NumPy loop: the end (t < sim_time - 1e-9), a snapshot due
    // (t >= next_snap - 1e-9) and a mass line due (t >= next_mass)
    if (!(t < p.rem_sim - HR(1.0e-9)) || t >= p.rem_snap - HR(1.0e-9) || t >= p.rem_mass) {
        st[HS_DT] = HR(0.0);
        return;
    }
    hreal smax = HR(0.0);
    bool wet = false;
    for (uint j = p.r0; j < p.r0 + p.wr; ++j) {
        smax = fmax(smax, rowr[2u * j]);
        wet = wet || rowr[2u * j + 1u] != HR(0.0);
    }
    hreal dt;
    if (!wet) {
        dt = fmin(p.dt_max, p.rem_sim - t);
    } else {
        dt = fmin(p.cfl * p.dx / fmax(smax, HR(1.0e-9)), p.dt_max);
        st[HS_CFLMIN] = fmin(st[HS_CFLMIN], dt);
        dt = fmin(dt, p.rem_sim - t);
        if (dt <= HR(0.0)) {
            st[HS_DT] = HR(0.0);
            st[HS_STOP] = HR(1.0);
            return;
        }
    }
    if (p.rem_snap < HR(1.0e30)) {
        dt = fmin(dt, fmax(p.rem_snap - t, HR(1.0e-6)));
    }
    if (p.rem_mass < HR(1.0e30)) {
        dt = fmin(dt, fmax(p.rem_mass - t, HR(1.0e-6)));
    }
    // land on each hydrograph's last sample, then the critical-depth inflow bound (two passes)
    hreal ta = p.t0 + t;
    for (uint pass = 0; pass < 2u; ++pass) {
        for (uint k = 0; k < p.n_src; ++k) {
            uint a = ser_off[k], b = ser_off[k + 1u];
            if (b > a && ser_t[b - 1u] > ta) {
                dt = fmin(dt, fmax(ser_t[b - 1u] - ta, HR(1.0e-6)));
            }
        }
        for (uint k = 0; k < p.n_src; ++k) {
            hreal ql = fabs(hyb_series(k, ta + HR(0.5) * dt, ser_off, ser_t, ser_q));
            if (!(ql > HR(0.0))) {
                continue;
            }
            hreal hcr = pow(ql * ql / p.g, p.p13);
            hreal hs = fmax(h[s_cell[k]], hcr);
            dt = fmin(dt, p.cfl * p.dx / (ql / hs + sqrt(p.g * hs)));
        }
    }
    st[HS_DT] = dt;
    if (p.physical != 0u) {
        st[HS_QIN] = hyb_add_sources(h, s_cell, ser_off, ser_t, ser_q, st, p, ta + HR(0.5) * dt, dt);
    }
}

// thread (i, j): x face (j, i) when j < ny, y face (j, i) when i < nx
kernel void k_faces_hyb(HYB_ARGS) {
    hreal dt = st[HS_DT];
    if (!(dt > HR(0.0))) {
        return;
    }
    if (gid.x > p.wc || gid.y > p.wr) {
        return;
    }
    uint i = p.c0 + gid.x, j = p.r0 + gid.y, nx = p.nx, ny = p.ny, w = nx + 1u;
    // ---- x face (j, i): between cells (j, i-1) and (j, i) ----
    if (j < ny) {
        uint f = j * w + i;
        hreal qn_ = HR(0.0);
        if (i >= 1u && i < nx) {
            uint l = j * nx + i - 1u, r = l + 1u;
            hreal hf = hyb_hfx(z, h, ok, p, j, i);
            hreal qc = qx[f];
            hreal hs = fmax(hf, p.h_dry);
            hreal qya = hyb_qy_avg(qy, p, j, i);
            hreal u = hf > p.h_dry ? qc / hs : HR(0.0);
            hreal v = hf > p.h_dry ? qya / hs : HR(0.0);
            hreal fr = HYB_HYPOT(u, v) / sqrt(p.g * hs);
            hreal beta = fmin(fmax((fr - p.fr_low) / (p.fr_high - p.fr_low), HR(0.0)), HR(1.0));
            hreal adv = HR(0.0), cf = HR(0.0);
            if (beta > HR(0.0)) {
                hreal uq = u * qc;
                hreal uq_w = HR(0.0), uq_e = HR(0.0);
                hreal un, vn;
                if (i >= 2u) {
                    hyb_uv_x(z, h, ok, qx, qy, p, j, i - 1u, un, vn);
                    uq_w = un * qx[f - 1u];
                }
                if (i + 1u <= nx - 1u) {
                    hyb_uv_x(z, h, ok, qx, qy, p, j, i + 1u, un, vn);
                    uq_e = un * qx[f + 1u];
                }
                hreal ax = u >= HR(0.0) ? (uq - uq_w) / p.dx : (uq_e - uq) / p.dx;
                hreal tq = v * qc;
                hreal tq_n = HR(0.0), tq_s = HR(0.0);
                if (j >= 1u) {
                    hyb_uv_x(z, h, ok, qx, qy, p, j - 1u, i, un, vn);
                    tq_n = vn * qx[f - w];
                }
                if (j + 1u < ny) {
                    hyb_uv_x(z, h, ok, qx, qy, p, j + 1u, i, un, vn);
                    tq_s = vn * qx[f + w];
                }
                ax = ax + (v >= HR(0.0) ? (tq - tq_n) / p.dy : (tq_s - tq) / p.dy);
                cf = beta * (fabs(u) / p.dx + fabs(v) / p.dy);
                adv = beta * ax - cf * qc;
            }
            // the centred stencil; at the domain's first / last interior face a zero outside
            // face is replaced by the face's own discharge (engine_hyb._open_neighbour)
            hreal q_w = qx[f - 1u], q_e = qx[f + 1u];
            if (i == 1u && q_w == HR(0.0)) {
                q_w = qc;
            }
            if (i == nx - 1u && q_e == HR(0.0)) {
                q_e = qc;
            }
            hreal qt = p.theta * qc + (HR(0.5) * (HR(1.0) - p.theta)) * (q_w + q_e);
            hreal slope = (hyb_eta(z, h, ok, r) - hyb_eta(z, h, ok, l)) / p.dx;
            hreal nf = HR(0.5) * (nman[l] + nman[r]);
            hreal qmag = p.fric2d != 0u ? HYB_HYPOT(qc, qya) : fabs(qc);
            qn_ = hyb_face_q(qc, hf, qt, adv, slope, nf, qmag, dt, cf, p);
        } else if (i == nx && hyb_free(p, MF_E)) {
            uint c = j * nx + nx - 1u;
            hreal inner = nx >= 2u ? hyb_eta(z, h, ok, c - 1u) : z[c];
            qn_ = hyb_free_out(qx[f], h[c], hyb_eta(z, h, ok, c), inner, nman[c], ok[c] != 0,
                               p.dx, dt, p);
        } else if (i == 0u && hyb_free(p, MF_W)) {
            uint c = j * nx;
            hreal inner = nx >= 2u ? hyb_eta(z, h, ok, c + 1u) : z[c];
            qn_ = -hyb_free_out(qx[f], h[c], hyb_eta(z, h, ok, c), inner, nman[c], ok[c] != 0,
                                p.dx, dt, p);
        }
        qxn[f] = qn_;
    }
    // ---- y face (j, i): between cells (j-1, i) and (j, i); +q flows south ----
    if (i < nx) {
        uint f = j * nx + i;
        hreal qn_ = HR(0.0);
        if (j >= 1u && j < ny) {
            uint a = (j - 1u) * nx + i, b = a + nx;
            hreal hf = hyb_hfy(z, h, ok, p, j, i);
            hreal qc = qy[f];
            hreal hs = fmax(hf, p.h_dry);
            hreal qxa = hyb_qx_avg(qx, p, j, i);
            hreal v = hf > p.h_dry ? qc / hs : HR(0.0);
            hreal u = hf > p.h_dry ? qxa / hs : HR(0.0);
            hreal fr = HYB_HYPOT(u, v) / sqrt(p.g * hs);
            hreal beta = fmin(fmax((fr - p.fr_low) / (p.fr_high - p.fr_low), HR(0.0)), HR(1.0));
            hreal adv = HR(0.0), cf = HR(0.0);
            if (beta > HR(0.0)) {
                hreal vq = v * qc;
                hreal vq_n = HR(0.0), vq_s = HR(0.0);
                hreal un, vn;
                if (j >= 2u) {
                    hyb_uv_y(z, h, ok, qx, qy, p, j - 1u, i, un, vn);
                    vq_n = vn * qy[f - nx];
                }
                if (j + 1u <= ny - 1u) {
                    hyb_uv_y(z, h, ok, qx, qy, p, j + 1u, i, un, vn);
                    vq_s = vn * qy[f + nx];
                }
                hreal ay = v >= HR(0.0) ? (vq - vq_n) / p.dy : (vq_s - vq) / p.dy;
                hreal tq = u * qc;
                hreal tq_w = HR(0.0), tq_e = HR(0.0);
                if (i >= 1u) {
                    hyb_uv_y(z, h, ok, qx, qy, p, j, i - 1u, un, vn);
                    tq_w = un * qy[f - 1u];
                }
                if (i + 1u < nx) {
                    hyb_uv_y(z, h, ok, qx, qy, p, j, i + 1u, un, vn);
                    tq_e = un * qy[f + 1u];
                }
                ay = ay + (u >= HR(0.0) ? (tq - tq_w) / p.dx : (tq_e - tq) / p.dx);
                cf = beta * (fabs(v) / p.dy + fabs(u) / p.dx);
                adv = beta * ay - cf * qc;
            }
            hreal q_n = qy[f - nx], q_s = qy[f + nx];
            if (j == 1u && q_n == HR(0.0)) {
                q_n = qc;
            }
            if (j == ny - 1u && q_s == HR(0.0)) {
                q_s = qc;
            }
            hreal qt = p.theta * qc + (HR(0.5) * (HR(1.0) - p.theta)) * (q_n + q_s);
            hreal slope = (hyb_eta(z, h, ok, b) - hyb_eta(z, h, ok, a)) / p.dy;
            hreal nf = HR(0.5) * (nman[a] + nman[b]);
            hreal qmag = p.fric2d != 0u ? HYB_HYPOT(qxa, qc) : fabs(qc);
            qn_ = hyb_face_q(qc, hf, qt, adv, slope, nf, qmag, dt, cf, p);
        } else if (j == ny && hyb_free(p, MF_S)) {
            uint c = (ny - 1u) * nx + i;
            hreal inner = ny >= 2u ? hyb_eta(z, h, ok, c - nx) : z[c];
            qn_ = hyb_free_out(qy[f], h[c], hyb_eta(z, h, ok, c), inner, nman[c], ok[c] != 0,
                               p.dy, dt, p);
        } else if (j == 0u && hyb_free(p, MF_N)) {
            uint c = i;
            hreal inner = ny >= 2u ? hyb_eta(z, h, ok, c + nx) : z[c];
            qn_ = -hyb_free_out(qy[f], h[c], hyb_eta(z, h, ok, c), inner, nman[c], ok[c] != 0,
                                p.dy, dt, p);
        }
        qyn[f] = qn_;
    }
}

// positivity: a cell's outgoing faces may take at most the water it holds
kernel void k_scale_hyb(HYB_ARGS) {
    hreal dt = st[HS_DT];
    if (!(dt > HR(0.0))) {
        return;
    }
    if (gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint i = p.c0 + gid.x, j = p.r0 + gid.y, nx = p.nx;
    uint c = j * nx + i, w = nx + 1u;
    hreal ow = fmax(-qxn[j * w + i], HR(0.0)) / p.dx;
    hreal oe = fmax(qxn[j * w + i + 1u], HR(0.0)) / p.dx;
    hreal on = fmax(-qyn[j * nx + i], HR(0.0)) / p.dy;
    hreal os = fmax(qyn[(j + 1u) * nx + i], HR(0.0)) / p.dy;
    hreal tot = dt * (ow + oe + on + os);
    scl[c] = (tot > h[c] && tot > HR(1.0e-12)) ? h[c] / tot : HR(1.0);
}

// scale each face by the cell it drains, then the published face speed from the old depth
kernel void k_limit_hyb(HYB_ARGS) {
    hreal dt = st[HS_DT];
    if (!(dt > HR(0.0))) {
        return;
    }
    if (gid.x > p.wc || gid.y > p.wr) {
        return;
    }
    uint i = p.c0 + gid.x, j = p.r0 + gid.y, nx = p.nx, ny = p.ny, w = nx + 1u;
    if (j < ny) {
        uint f = j * w + i;
        hreal q = qxn[f];
        if (q < HR(0.0) && i < nx) {
            q = q * scl[j * nx + i];
        } else if (q > HR(0.0) && i > 0u) {
            q = q * scl[j * nx + i - 1u];
        }
        qxn[f] = q;
        hreal hf;
        if (i == 0u) {
            hf = h[j * nx];
        } else if (i == nx) {
            hf = h[j * nx + nx - 1u];
        } else {
            hf = hyb_hfx(z, h, ok, p, j, i);
        }
        vxf[f] = hyb_face_speed(q, hf, p);
    }
    if (i < nx) {
        uint f = j * nx + i;
        hreal q = qyn[f];
        if (q < HR(0.0) && j < ny) {
            q = q * scl[j * nx + i];
        } else if (q > HR(0.0) && j > 0u) {
            q = q * scl[(j - 1u) * nx + i];
        }
        qyn[f] = q;
        hreal hf;
        if (j == 0u) {
            hf = h[i];
        } else if (j == ny) {
            hf = h[(ny - 1u) * nx + i];
        } else {
            hf = hyb_hfy(z, h, ok, p, j, i);
        }
        vyf[f] = hyb_face_speed(q, hf, p);
    }
}

kernel void k_cont_hyb(HYB_ARGS) {
    hreal dt = st[HS_DT];
    if (!(dt > HR(0.0))) {
        return;
    }
    if (gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint i = p.c0 + gid.x, j = p.r0 + gid.y, nx = p.nx;
    uint c = j * nx + i, w = nx + 1u;
    hreal div = (qxn[j * w + i + 1u] - qxn[j * w + i]) / p.dx
                + (qyn[(j + 1u) * nx + i] - qyn[j * nx + i]) / p.dy;
    hreal hn = fmax(HR(0.0), h[c] - dt * div);
    h[c] = ok[c] != 0 ? hn : HR(0.0);
}

kernel void k_end_hyb(HYB_ARGS) {
    if (gid.x != 0u || gid.y != 0u) {
        return;
    }
    hreal dt = st[HS_DT];
    if (!(dt > HR(0.0))) {
        return;
    }
    uint nx = p.nx, ny = p.ny, w = nx + 1u;
    hreal se = HR(0.0), sw = HR(0.0), ss = HR(0.0), sn = HR(0.0);
    for (uint j = 0; j < ny; ++j) {
        se += fmax(qxn[j * w + nx], HR(0.0));
        sw += fmax(-qxn[j * w], HR(0.0));
    }
    for (uint i = 0; i < nx; ++i) {
        ss += fmax(qyn[ny * nx + i], HR(0.0));
        sn += fmax(-qyn[i], HR(0.0));
    }
    hreal q_out = (se * p.dy + sw * p.dy + ss * p.dx + sn * p.dx) * dt;
    st[HS_VOUT] += q_out;
    st[HS_QOUT] = q_out / dt;
    hreal t = st[HS_T];
    if (p.physical == 0u) {
        st[HS_QIN] = hyb_add_sources(h, s_cell, ser_off, ser_t, ser_q, st, p,
                                     p.t0 + t + HR(0.5) * dt, dt);
    }
    st[HS_LASTDT] = dt;
    st[HS_MINDT] = fmin(st[HS_MINDT], dt);
    st[HS_STEPS] += HR(1.0);
    st[HS_T] = t + dt;
}

// thread (i, j): copy the new faces it owns; for a cell, the peaks after this step
kernel void k_record_hyb(HYB_ARGS) {
    hreal dt = st[HS_DT];
    if (!(dt > HR(0.0))) {
        return;
    }
    if (gid.x > p.wc || gid.y > p.wr) {
        return;
    }
    uint i = p.c0 + gid.x, j = p.r0 + gid.y, nx = p.nx, ny = p.ny, w = nx + 1u;
    if (j < ny) {
        qx[j * w + i] = qxn[j * w + i];
    }
    if (i < nx) {
        qy[j * nx + i] = qyn[j * nx + i];
    }
    if (gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint c = j * nx + i;
    if (ok[c] == 0) {
        return;
    }
    hreal th = (p.t0 + st[HS_T]) / HR(3600.0);
    hreal hc = h[c];
    hreal vx = fmax(fabs(vxf[j * w + i]), fabs(vxf[j * w + i + 1u]));
    hreal vy = fmax(fabs(vyf[j * nx + i]), fabs(vyf[(j + 1u) * nx + i]));
    hreal spd = HYB_HYPOT(vx, vy);
    if (hc > hmax[c]) {
        tmax[c] = th;
        hmax[c] = hc;
    }
    if (arr[c] < HR(0.0) && hc >= p.arr_thresh) {
        arr[c] = th;
    }
    vmax[c] = fmax(vmax[c], spd);
    hvmax[c] = fmax(hvmax[c], hc > p.dry_m ? hc * spd : HR(0.0));
}
