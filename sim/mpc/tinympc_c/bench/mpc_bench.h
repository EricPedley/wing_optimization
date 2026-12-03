#pragma once
#include <stdint.h>

typedef struct {
    uint32_t n, coreHz;
    uint32_t cycMin, cycMax, cycMean;   // per solve
    uint32_t cycPerIter, cycFixed;      // least-squares fit: cycles = fixed + perIter * iters
    uint32_t itMean100, itMax;          // mean iterations x100
    uint32_t itMismatch;                // solves whose iteration count differs from the Python solver's
    uint32_t uErrMicro;                 // max |u - u_python| x1e6 (scaled inputs)
    uint32_t nx, nu, nh, maxIter;
} mpcBenchResult_t;

void mpcBenchRun(mpcBenchResult_t *r);
