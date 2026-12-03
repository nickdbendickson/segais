// Float build of kernels_hyb.metal on the CPU: the GPU's precision (Metal has no double) on a
// computer without a Mac, for tests of the Metal path's arithmetic. Not used by a normal run.
#define HYB_F32 1
#include "cpu_kernels_hyb.cpp"
