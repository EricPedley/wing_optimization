// The flashed INS (ins_part.inc, ts_ins.h) run over a flight log: sim/sysid/ins_replay.py feeds it
// the log's IMU, motor rpm, servo pulses and GPS fixes at the policy's 250 Hz step and reads back
// the filter's full state every step.
//
// usage: replay [aero_on]   (1, the default, fuses the force model as the firmware does; 0 not)
// stdin, one row per 4 ms step:
//   t gyro[3] (Betaflight deg/s) acc[3] (raw, 2048 = 1 g) rpmR rpmL servoL servoR gpsNew
//   lat lon (1e-7 deg) alt (cm) vN vE vD (cm/s)
// stdout, one row per step:
//   t phase settled gpsNew pos[3] vel[3] q[4] bg[3] ba[3] wind[3] om[3] resPos resVel
//   world: x west, y up, z north (m, m/s, from the first fix); body: aero (x nose, y right,
//   z belly); q body -> world (w x y z); resPos/resVel: |INS - GPS| before a fix's update (nan
//   otherwise)
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rnn_policy_data.h"
#define RNN_HOT
#define RNN_NX 19
#define RNN_BUILTIN 0
typedef uint32_t timeMs_t;
typedef struct { int32_t lat, lon, altCm; } gpsLocation_t;
#define DEBUG_SET(a, b, c) ((void)(dbg[b] = (c)))
static long dbg[8];
#define cmp32(a, b) ((int32_t)((uint32_t)(a) - (uint32_t)(b)))
static float clipf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
static float now_s;
#define SEV_WARNING 4
#define SEV_INFO 6
static void status(int s, const char *t) { (void)s; fprintf(stderr, "%7.2f  %s\n", now_s, t); }
static float xNow[RNN_NX] = {0, 0, 0, 0, 0, 0, 1};
static float windEst[3];
static bool active;
static bool gyroIsCalibrationComplete(void) { return true; }
static bool accIsCalibrationComplete(void) { return true; }
static const float rnnServoSign[2] = {-1.0f, 1.0f};
static const float rnnServoDegPerUs = 0.09f;
static float servoMid[2] = {1500.0f, 1550.0f};
static float elevEst[2];
static int replayAeroOn = 1;
#define TS_INS_X float
#define TS_INS_HOT
#include "ts_ins.h"
#include "ins_part.inc"

int main(int argc, char **argv)
{
    if (argc > 1) replayAeroOn = atoi(argv[1]);
    double t;
    float gb[3], ab[3];
    int gn;
    (void)dbg; (void)xNow; (void)active; (void)clipf;
    while (scanf("%lf %f %f %f %f %f %f %f %f %f %f %d %d %d %d %hd %hd %hd", &t, gb, gb + 1, gb + 2,
                 ab, ab + 1, ab + 2, in.rpm, in.rpm + 1, in.servoUs, in.servoUs + 1, &gn, &in.lat,
                 &in.lon, &in.altCm, in.velNED, in.velNED + 1, in.velNED + 2) == 18) {
        for (int i = 0; i < 3; i++) { gb[i] *= 0.0174532925f; ab[i] = ab[i] / 2048.f * 9.81f; }
        bfToAero(gb, in.g);
        bfToAero(ab, in.a);
        const float dt = 0.004f;
        now_s = (float)t;
        in.dt = dt; in.ms = (uint32_t)(t * 1000) + 100000; in.armed = 1; in.gpsNew = gn;
        // the firmware's step order (rnn_policy.c), the GPS residual before its update
        float rp = NAN, rv = NAN;
        insUpdate(dt); insPredictCov(0, dt); insPredictCov(1, dt); insHfStep(dt); insUpdateRest();
        if (gn && insPhase == INS_RUN && insPredicted) {
            float p[3];
            geoToLocal(in.lat, in.lon, in.altCm, p);
            rp = sqrtf((ins.pos[0] - p[0]) * (ins.pos[0] - p[0]) + (ins.pos[1] - p[1]) * (ins.pos[1] - p[1])
                       + (ins.pos[2] - p[2]) * (ins.pos[2] - p[2]));
            const float gv[3] = {-in.velNED[1] * .01f, -in.velNED[2] * .01f, in.velNED[0] * .01f};
            rv = sqrtf((ins.vel[0] - gv[0]) * (ins.vel[0] - gv[0]) + (ins.vel[1] - gv[1]) * (ins.vel[1] - gv[1])
                       + (ins.vel[2] - gv[2]) * (ins.vel[2] - gv[2]));
        }
        for (int k = 0; k < 6; k++) insGpsPart(k, k + 1);
        insHeadingCheck();
        for (int k = 0; k <= 7; k++) insAeroPart(k);
        const float *q = insPhase == INS_RUN ? ins.q : ahrsQ;
        printf("%.4f %d %d %d", t, (int)insPhase, (int)insSettled, gn);
        for (int i = 0; i < 3; i++) printf(" %.4f", ins.pos[i]);
        for (int i = 0; i < 3; i++) printf(" %.4f", ins.vel[i]);
        for (int i = 0; i < 4; i++) printf(" %.6f", q[i]);
        for (int i = 0; i < 3; i++) printf(" %.6f", ins.bg[i]);
        for (int i = 0; i < 3; i++) printf(" %.5f", ins.ba[i]);
        for (int i = 0; i < 3; i++) printf(" %.4f", ins.wind[i]);
        for (int i = 0; i < 3; i++) printf(" %.5f", ins.om[i]);
        printf(" %.3f %.3f\n", rp, rv);
    }
    return 0;
}
