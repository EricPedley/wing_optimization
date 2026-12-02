/* TinyMPC timing on the flight controller: the closed-loop sequence of solves
 * the Python controller made (tiny_vectors.h), warm-started in order, each
 * timed with the DWT cycle counter and checked against the Python answer. */
#include <math.h>
#include <string.h>

#include "platform.h"
#include "drivers/system.h"

#include "mpc/mpc_bench.h"
#include "mpc/tiny.h"
#include "mpc/tiny_vectors.h"

static tiny_work_t work;

void mpcBenchRun(mpcBenchResult_t *r)
{
    memset(r, 0, sizeof(*r));
    tiny_init(&work);
    double si = 0, sc = 0, sii = 0, sic = 0;
    float uerr = 0;
    r->cycMin = UINT32_MAX;
    for (int k = 0; k < TINY_NVEC; k++) {
        float u[TINY_NU];
        const uint32_t c0 = getCycleCounter();
        const int it = tiny_solve(&work, tiny_vec_x0[k], u);
        const uint32_t c = getCycleCounter() - c0;
        if (c < r->cycMin) r->cycMin = c;
        if (c > r->cycMax) r->cycMax = c;
        if ((uint32_t)it > r->itMax) r->itMax = it;
        if (it != tiny_vec_iters[k]) r->itMismatch++;
        for (int a = 0; a < TINY_NU; a++) {
            const float e = fabsf(u[a] - tiny_vec_u[k][a]);
            if (e > uerr) uerr = e;
        }
        si += it; sc += c; sii += (double)it * it; sic += (double)it * c;
    }
    const double n = TINY_NVEC;
    const double slope = (n * sic - si * sc) / (n * sii - si * si);
    r->n = TINY_NVEC;
    r->coreHz = SystemCoreClock;
    r->cycMean = (uint32_t)(sc / n);
    r->cycPerIter = (uint32_t)slope;
    r->cycFixed = (uint32_t)fmax(0.0, (sc - slope * si) / n);
    r->itMean100 = (uint32_t)(100.0 * si / n);
    r->uErrMicro = (uint32_t)(uerr * 1e6f);
    r->nx = TINY_NX; r->nu = TINY_NU; r->nh = TINY_NH; r->maxIter = tiny_max_iter;
}
