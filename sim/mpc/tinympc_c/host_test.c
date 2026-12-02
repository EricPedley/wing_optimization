/* Host check of tiny.c against the Python TinyMPC's answers (tiny_vectors.h):
 * the same warm-started sequence of solves. */
#include <math.h>
#include <stdio.h>
#include <time.h>

#include "tiny.h"
#include "tiny_vectors.h"

int main(void)
{
    static tiny_work_t w;
    tiny_init(&w);
    double maxdiff = 0, maxref = 0;
    int itdiff = 0, itsum = 0, itmax = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int k = 0; k < TINY_NVEC; k++) {
        float u[TINY_NU];
        int it = tiny_solve(&w, tiny_vec_x0[k], u);
        itsum += it;
        if (it > itmax) itmax = it;
        if (it != tiny_vec_iters[k]) itdiff++;
        for (int a = 0; a < TINY_NU; a++) {
            double d = fabs(u[a] - tiny_vec_u[k][a]);
            if (d > maxdiff) maxdiff = d;
            if (fabs(tiny_vec_u[k][a]) > maxref) maxref = fabs(tiny_vec_u[k][a]);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double us = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e3 / TINY_NVEC;
    printf("%d solves: max |u_c - u_py| %.3g (max |u| %.3g, scaled); iters mean %.2f max %d; "
           "iteration count differs on %d; %.2f us/solve on host\n",
           TINY_NVEC, maxdiff, maxref, (double)itsum / TINY_NVEC, itmax, itdiff, us);
    return 0;
}
