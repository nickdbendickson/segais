// CPU build of kernels_hyb.metal (Boann HYB): the same kernel source, called once per "thread" in
// the order the GPU runs the dispatches of one step. backends.CpuBackend compiles this file with
// the system C++ compiler at first use and calls mf_run_batch through ctypes. hreal is double here
// (kernels_hyb.metal); cpu_kernels_hyb_f32.cpp is the float build (the GPU's precision).
// The kernels make no reductions across threads (per-row partials, then one thread), so the
// OpenMP build gives the same bits on any number of cores.
#include <algorithm>
#include <cmath>
#include "mf_shim.h"
#include "kernels_hyb.metal"

#if defined(_OPENMP)
#define HYB_PAR_ROWS MF_PRAGMA(omp parallel for schedule(static) if (hgt > 1 && (size_t)w * hgt >= 4096))
#define HYB_PAR_ROWS_1 MF_PRAGMA(omp parallel for schedule(static) if (hgt > 64))
#else
#define HYB_PAR_ROWS
#define HYB_PAR_ROWS_1
#endif

typedef void (*hyb_kernel)(const hreal*, const hreal*, hreal*, hreal*, hreal*, hreal*, hreal*,
                           hreal*, hreal*, hreal*, const uchar*, hreal*, hreal*, hreal*, hreal*,
                           hreal*, hreal*, const uint*, const uint*, const hreal*, const hreal*,
                           hreal*, const Params&, uint2);

template <hyb_kernel K>
static inline void hyb_call(void** b, const Params& p, uint x, uint y) {
    uint2 g = {x, y};
    K((const hreal*)b[0], (const hreal*)b[1], (hreal*)b[2], (hreal*)b[3], (hreal*)b[4],
      (hreal*)b[5], (hreal*)b[6], (hreal*)b[7], (hreal*)b[8], (hreal*)b[9], (const uchar*)b[10],
      (hreal*)b[11], (hreal*)b[12], (hreal*)b[13], (hreal*)b[14], (hreal*)b[15], (hreal*)b[16],
      (const uint*)b[17], (const uint*)b[18], (const hreal*)b[19], (const hreal*)b[20],
      (hreal*)b[21], p, g);
}

template <hyb_kernel K>
static void hyb_dispatch(void** b, const Params& p, uint w, uint hgt) {
    HYB_PAR_ROWS
    for (uint y = 0; y < hgt; ++y) {
        for (uint x = 0; x < w; ++x) {
            hyb_call<K>(b, p, x, y);
        }
    }
}

// one thread per row (k_rows_hyb): its own pragma, the rows are few but each is a whole row's work
static void hyb_dispatch_rows(void** b, const Params& p, uint hgt) {
    HYB_PAR_ROWS_1
    for (uint y = 0; y < hgt; ++y) {
        hyb_call<k_rows_hyb>(b, p, 0u, y);
    }
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int hyb_real_size(void) { return (int)sizeof(hreal); }

// up to nsteps steps on the wet window (Params r0, c0, wr, wc); stops early once k_begin_hyb has
// set dt = 0 (the batch's stop time)
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    const hreal* st = (const hreal*)b[21];
    int s = 0;
    for (; s < nsteps; ++s) {
        hyb_dispatch_rows(b, p, p.wr);
        hyb_call<k_begin_hyb>(b, p, 0u, 0u);
        if (!(st[HS_DT] > 0.0)) {
            break;
        }
        hyb_dispatch<k_faces_hyb>(b, p, p.wc + 1u, p.wr + 1u);
        hyb_dispatch<k_scale_hyb>(b, p, p.wc, p.wr);
        hyb_dispatch<k_limit_hyb>(b, p, p.wc + 1u, p.wr + 1u);
        hyb_dispatch<k_cont_hyb>(b, p, p.wc, p.wr);
        hyb_call<k_end_hyb>(b, p, 0u, 0u);
        hyb_dispatch<k_record_hyb>(b, p, p.wc + 1u, p.wr + 1u);
    }
    return s;
}
}
