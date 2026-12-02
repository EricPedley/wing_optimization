/* The firmware controller (flight/tailsitter_mpc.c) on Betaflight-frame inputs
 * synthesized from the Python closed loop, against the Python controller.
 *
 *   G=<dir>; PYTHONPATH=. uv run --with tinympc python -m sim.mpc.tinympc_c.export_bf $G
 *   BF=<betaflight>/src/main; mkdir -p $G/inc/flight; cp $BF/flight/{tailsitter_mpc.h,tiny.h} $G/inc/flight/
 *   gcc -O2 -DTSMPC_HOST_TEST -I $G/inc -I $G -I $BF -I $BF/flight host_ctrl_test.c \
 *       $BF/flight/tailsitter_mpc.c $BF/flight/tiny.c $G/tiny_data.c -lm && ./a.out
 * (export_bf's tailsitter_mpc_params.h and tiny_data.c/h must also be the ones in $BF/flight.) */
#include <math.h>
#include <stdio.h>
#include "flight/tailsitter_mpc.h"
#include "tailsitter_mpc_vectors.h"

int main(void)
{
    tailsitterMpcReset();
    double maxd[4] = {0}, maxu[4] = {0};
    for (int k = 0; k < TSMPC_NVEC; k++) {
        float u[4];
        tailsitterMpcStep(tsmpc_vec_q[k], tsmpc_vec_gyro[k], tsmpc_vec_rpm[k], u);
        for (int a = 0; a < 4; a++) {
            double d = fabs(u[a] - tsmpc_vec_u[k][a]);
            if (d > maxd[a]) maxd[a] = d;
            if (fabs(tsmpc_vec_u[k][a]) > maxu[a]) maxu[a] = fabs(tsmpc_vec_u[k][a]);
        }
    }
    printf("%d steps: max |u_fw - u_py|: elevon L %.3g R %.3g deg, pwm R %.3g L %.3g (outputs up to %.1f, %.1f deg, %.2f, %.2f)\n",
           TSMPC_NVEC, maxd[0], maxd[1], maxd[2], maxd[3], maxu[0], maxu[1], maxu[2], maxu[3]);
    return 0;
}
