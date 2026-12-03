// The few Metal Shading Language names kernels_hyb.metal uses, for its CPU build
// (cpu_kernels_hyb.cpp). One "GPU thread" is one call of the kernel function.
// Quoted from the Boann shim so the HYB CPU library compiles inside Segais.
#ifndef MF_SHIM_H
#define MF_SHIM_H
#define MF_CPU 1
#include <cmath>
#include <cstdint>
#include <cstring>

typedef uint32_t uint;
typedef unsigned char uchar;
struct uint2 {
    uint x, y;
};

#define kernel
#define device
#define constant const
#define thread
#define B(i)
#define GID

using std::fabs;
using std::fmax;
using std::fmin;
using std::pow;
using std::sqrt;

typedef uint atomic_uint;
enum mf_memory_order { memory_order_relaxed };

#if defined(_OPENMP)
extern "C" {
void omp_set_num_threads(int);
int omp_get_max_threads(void);
}
#define MF_PRAGMA(x) _Pragma(#x)
#define MF_PAR_FOR_IF(cond) \
    MF_PRAGMA(omp parallel for schedule(static) if ((cond) && hgt > 1 && (size_t)w * hgt >= 4096))
#define MF_PAR_FOR MF_PAR_FOR_IF(true)
inline uint atomic_fetch_max_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (v > o && !__atomic_compare_exchange_n(a, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return o;
}
inline uint atomic_fetch_min_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (v < o && !__atomic_compare_exchange_n(a, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return o;
}
inline uint atomic_fetch_add_explicit(atomic_uint* a, uint v, mf_memory_order) {
    return __atomic_fetch_add(a, v, __ATOMIC_RELAXED);
}
extern "C" int mf_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
}
#else
#define MF_PAR_FOR_IF(cond)
#define MF_PAR_FOR
inline uint atomic_fetch_max_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    if (v > o) *a = v;
    return o;
}
inline uint atomic_fetch_min_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    if (v < o) *a = v;
    return o;
}
inline uint atomic_fetch_add_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    *a = o + v;
    return o;
}
extern "C" int mf_threads(int) { return 1; }
#endif
template <typename T> inline T simd_sum(T v) { return v; }
template <typename T> inline T simd_max(T v) { return v; }
template <typename T> inline T simd_min(T v) { return v; }
inline bool simd_is_first() { return true; }
template <typename T, typename U> inline T as_type(U u) {
    static_assert(sizeof(T) == sizeof(U), "as_type: sizes differ");
    T t;
    std::memcpy(&t, &u, sizeof t);
    return t;
}
#endif
