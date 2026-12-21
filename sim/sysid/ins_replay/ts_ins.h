// GPS-aided inertial navigation for the tailsitter (no baro, no magnetometer):
// the sensors the flight controller has, simulated, and the estimator that
// fuses them.  One header for the training env, the bench (bench_lib.c) and
// the firmware (Betaflight flight/rnn_policy.c), so all three run the same
// filter on the same kind of data.
//
// Frames as the plant: world y up; attitude q (w x y z) body (aero: x nose,
// y right, z belly) -> world; body rates and specific force in the body.
//
// Sensors (TSSens), sampled at the control period dt:
//   gyro   body rate + bias (constant per episode) + white noise
//   accel  specific force (a - g) in the body + bias + white noise; the mean
//          over the step (the true delta-velocity / dt), as an integrating IMU
//   GPS    every gps_period steps (u-blox M10 NAV-PVT at 10 Hz): position and
//          velocity gps_delay steps old; position error a Gauss-Markov drift
//          (horizontal / vertical std, tau) plus white noise, velocity white
//          noise (horizontal / vertical std)
// The estimator (TSIns): an error-state EKF on position, velocity, attitude,
// gyro and accel bias (15 states), propagated with the IMU every step and
// corrected with GPS position and velocity.  The GPS is compared with the
// estimate from gps_delay steps back (a ring of past estimates) and the
// correction applied now.  Heading is observable only through accelerations
// (GPS velocity vs the integrated accel): the lap frame is the estimator's
// own, anchored where the policy engages, so absolute heading never matters.
#pragma once

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef TS_INS_REAL
#define TS_INS_REAL float
#endif
#ifndef TS_INS_X
#define TS_INS_X double          // the true / plant state's element type (the env's real)
#endif
typedef TS_INS_X ins_x;
#ifndef TS_INS_HOT
#define TS_INS_HOT                 // (a flight controller builds its hot paths for speed)
#endif
typedef TS_INS_REAL ins_real;

#define INS_N 18           // p v th bg ba wind (world, the airflow's velocity)
#define INS_HIST 64            // past estimates kept (control steps) > the GPS delay
#define INS_G 9.81

typedef struct {
    // sensor noise (per control-step sample) and the GPS
    ins_real gyro_noise, gyro_bias;        // rad/s: white std, bias std (per axis, per episode)
    ins_real acc_noise, acc_bias;          // m/s^2
    ins_real gps_ph, gps_pv, gps_tau;      // position drift std horizontal / vertical (m), its time constant (s)
    ins_real gps_pw;                       // position white noise std (m)
    ins_real gps_vh, gps_vv;               // velocity white std horizontal / vertical (m/s)
    int gps_period, gps_delay;             // control steps
    // the filter's gyro-bias prior (rad/s per axis; 0: 2 x gyro_bias, the sensor's draw). A gyro
    // calibrated at arming is left ~0.1 deg/s off; the 2 x 0.57 deg/s prior lets the nose-axis bias
    // estimate wander in a calm hover, and the heading with it (sim/rl/puffer/ins_exp heading2:
    // 50-100 deg after 100 s; a 0.2 deg/s prior 12-14 deg, still better for a true bias up to 0.6)
    ins_real gyro_bias_prior;
} TSInsParam;

// the defaults: a 250 Hz loop, an M10 at 10 Hz with ~100 ms latency, an IMU on
// a vibrating airframe (the white noise is mostly vibration)
static inline void ts_ins_default(TSInsParam *p) {
    p->gyro_noise = 0.02f; p->gyro_bias = 0.01f;          // ~1.1 deg/s, ~0.6 deg/s
    p->acc_noise = 0.5f; p->acc_bias = 0.2f;              // m/s^2
    p->gps_ph = 0.8f; p->gps_pv = 1.5f; p->gps_tau = 60.0f; p->gps_pw = 0.2f;
    p->gps_vh = 0.08f; p->gps_vv = 0.15f;
    p->gps_period = 25; p->gps_delay = 25;
    p->gyro_bias_prior = 0;
}

// --- small math ---------------------------------------------------------------------

static inline void ins_qrot(const ins_real q[4], ins_real R[3][3]) {
    const ins_real w = q[0], x = q[1], y = q[2], z = q[3];
    R[0][0] = 1 - 2 * (y * y + z * z); R[0][1] = 2 * (x * y - w * z);     R[0][2] = 2 * (x * z + w * y);
    R[1][0] = 2 * (x * y + w * z);     R[1][1] = 1 - 2 * (x * x + z * z); R[1][2] = 2 * (y * z - w * x);
    R[2][0] = 2 * (x * z - w * y);     R[2][1] = 2 * (y * z + w * x);     R[2][2] = 1 - 2 * (x * x + y * y);
}
// q <- q (x) exp(th / 2): a body-frame rotation vector th
static inline void ins_qrotvec(ins_real q[4], const ins_real th[3]) {
    const ins_real a = sqrtf((float)(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]));
    ins_real d[4];
    if (a < 1e-8f) { d[0] = 1; d[1] = th[0] / 2; d[2] = th[1] / 2; d[3] = th[2] / 2; }
    else {
        const ins_real s = sinf((float)(a / 2)) / a;
        d[0] = cosf((float)(a / 2)); d[1] = th[0] * s; d[2] = th[1] * s; d[3] = th[2] * s;
    }
    const ins_real o[4] = {q[0] * d[0] - q[1] * d[1] - q[2] * d[2] - q[3] * d[3],
                           q[0] * d[1] + q[1] * d[0] + q[2] * d[3] - q[3] * d[2],
                           q[0] * d[2] - q[1] * d[3] + q[2] * d[0] + q[3] * d[1],
                           q[0] * d[3] + q[1] * d[2] - q[2] * d[1] + q[3] * d[0]};
    const ins_real n = sqrtf((float)(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]));
    for (int i = 0; i < 4; i++) q[i] = o[i] / n;
}

// --- the sensors (simulation side) --------------------------------------------------

typedef struct {
    TSInsParam p;
    unsigned int rng;
    ins_real bg[3], ba[3];                 // this episode's biases
    ins_real gm[3];                        // GPS position drift
    ins_real hist_p[INS_HIST][3], hist_v[INS_HIST][3];   // the true past, for the GPS delay
    int head, tick;
} TSSens;

static inline ins_real ins_unif(unsigned int *s) {
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
    return (ins_real)((*s >> 8) * (1.0 / 16777216.0));
}
static inline ins_real ins_normal(unsigned int *s) {
    ins_real u1 = ins_unif(s), u2 = ins_unif(s);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf((float)u1)) * cosf((float)(6.2831853f * u2));
}

static void ts_sens_reset(TSSens *s, const TSInsParam *p, unsigned int seed, const ins_real p0[3], const ins_real v0[3]) {
    s->p = *p;
    s->rng = seed ? seed : 1;
    for (int i = 0; i < 3; i++) {
        s->bg[i] = p->gyro_bias * ins_normal(&s->rng);
        s->ba[i] = p->acc_bias * ins_normal(&s->rng);
        s->gm[i] = 0;                      // the lap is anchored at engage: only the drift since then matters
    }
    for (int k = 0; k < INS_HIST; k++)
        for (int i = 0; i < 3; i++) { s->hist_p[k][i] = p0[i]; s->hist_v[k][i] = v0[i]; }
    s->head = 0;
    s->tick = 0;
}

// one control step of the true motion, x0 -> x1 (the plant's 19-state layout,
// doubles from the env), dt: the IMU over the step; returns 1 with a GPS fix
// in gps_p, gps_v (gps_delay steps old) on the steps one arrives
static int ts_sens_step(TSSens *s, const ins_x *x0, const ins_x *x1, ins_real dt,
                        ins_real gyro[3], ins_real acc[3], ins_real gps_p[3], ins_real gps_v[3]) {
    // the mean specific force over the step, world, in the mid-step body
    const ins_real fw[3] = {(ins_real)((x1[3] - x0[3]) / dt), (ins_real)((x1[4] - x0[4]) / dt + INS_G),
                            (ins_real)((x1[5] - x0[5]) / dt)};
    ins_real qm[4], R[3][3];
    for (int i = 0; i < 4; i++) qm[i] = (ins_real)(0.5 * (x0[6 + i] + x1[6 + i]));
    const ins_real n = sqrtf((float)(qm[0] * qm[0] + qm[1] * qm[1] + qm[2] * qm[2] + qm[3] * qm[3]));
    for (int i = 0; i < 4; i++) qm[i] /= n;
    ins_qrot(qm, R);
    for (int i = 0; i < 3; i++) {
        acc[i] = R[0][i] * fw[0] + R[1][i] * fw[1] + R[2][i] * fw[2] + s->ba[i] + s->p.acc_noise * ins_normal(&s->rng);
        gyro[i] = (ins_real)(0.5 * (x0[10 + i] + x1[10 + i])) + s->bg[i] + s->p.gyro_noise * ins_normal(&s->rng);
#ifdef TS_GYRO_MAX
        // the gyro's full scale (rad/s; 2000 deg/s = 34.9): a tumble past it saturates the INS's rates
        if (gyro[i] > (ins_real)TS_GYRO_MAX) gyro[i] = (ins_real)TS_GYRO_MAX;
        if (gyro[i] < -(ins_real)TS_GYRO_MAX) gyro[i] = -(ins_real)TS_GYRO_MAX;
#endif
    }
    // the GPS drift (Gauss-Markov) and the delay line of the true position / velocity
    const ins_real ag = expf((float)(-dt / s->p.gps_tau)), sg = sqrtf((float)(1 - ag * ag));
    for (int i = 0; i < 3; i++) s->gm[i] = ag * s->gm[i] + sg * (i == 1 ? s->p.gps_pv : s->p.gps_ph) * ins_normal(&s->rng);
    s->head = (s->head + 1) % INS_HIST;
    for (int i = 0; i < 3; i++) { s->hist_p[s->head][i] = (ins_real)x1[i]; s->hist_v[s->head][i] = (ins_real)x1[3 + i]; }
    s->tick++;
    if (s->tick % s->p.gps_period) return 0;
    const int k = (s->head - s->p.gps_delay + INS_HIST) % INS_HIST;
    for (int i = 0; i < 3; i++) {
        gps_p[i] = s->hist_p[k][i] + s->gm[i] + s->p.gps_pw * ins_normal(&s->rng);
        gps_v[i] = s->hist_v[k][i] + (i == 1 ? s->p.gps_vv : s->p.gps_vh) * ins_normal(&s->rng);
    }
    return 1;
}

// --- the estimator (flight side) ----------------------------------------------------

// the fitted force model (sim/flat_indi/phi_model.py, phi-theory: Tal & Karaman) the wind
// fusion predicts the accelerometer with: body force from thrust per side, elevons and the
// body air velocity; Fy = 0
#define INS_NF 16
typedef struct {
    ins_real kx, kz, c_DV, c_LV, c_dT, c_dV, alpha0, cT, mass;
    // or (use_feat) the estimation fit (sim/rl/puffer/fit_force.py): specific force x, z =
    // coefficients . ts_ins_feat(body air velocity, thrust per side cT rpm^2, elevons)
    int use_feat;
    ins_real cx[INS_NF], cz[INS_NF];
    int fuse_y;                            // (use_feat) the body-y specific force fused too: ts_ins_fy
} TSAeroModel;

// the body-y specific force (the side force: the span's airflow; sim/rl/puffer/ins_exp,
// sparse_force_sym.py's 8-term selection on the JAX plant's Dryden laps, export_models.py; held-out
// residual 0.03 m/s^2, fused with sigma TS_INS_Y_SIGMA, 10x: the real airframe fits worse).  Inputs
// z = (u v w |vb| T dT ds dd p q r - mu) / sd, clipped to +-3 (the fit's range); T = TR + TL,
// dT = TR - TL, ds = dL + dR, dd = dL - dR (d_lr order), p q r the body rate.  Replay (wind error,
// horizontal, W20 <= 4 / 6 / 8): 0.81 / 1.40 / 1.84 m/s -> 0.58 / 0.84 / 1.23, mostly the span's
#define TS_INS_Y_SIGMA 0.3f
// fused only with this much airflow over the nose (body x, m/s; the fit's laps: 5.2 +- 2.6): in a
// hover (in wind too: the air from below or the side) the model is off its data -- fused there it
// made the full env's wind estimate worse (median 1.04 -> 1.35 m/s at < 2 m/s ground speed).  Gated
// at 5 m/s (gate_SW21 on test40, W20 <= 8, horizontal wind error rms by ground speed < 2 / 2-6 / 6-12
// / > 12 m/s): 1.98 / 2.49 / 2.99 / 2.35 -> 2.12 / 2.35 / 2.28 / 2.29 (3 m/s: 2.44 in the hover)
#ifndef TS_INS_Y_VMIN
#define TS_INS_Y_VMIN 5.0f
#endif

// fit_force.py's feat(), one sample
static inline void ts_ins_feat(const ins_real vb[3], const ins_real T_rl[2], const ins_real d_lr[2], ins_real f[INS_NF]) {
    const ins_real u = vb[0], v = vb[1], w = vb[2];
    const ins_real V = sqrtf((float)(u * u + v * v + w * w)), T = T_rl[0] + T_rl[1], ds = d_lr[0] + d_lr[1];
    const ins_real dTd = T_rl[0] * d_lr[1] + T_rl[1] * d_lr[0];
    f[0] = 1; f[1] = T; f[2] = T * u; f[3] = V * u; f[4] = V * w; f[5] = u * fabsf((float)u); f[6] = w * fabsf((float)w);
    f[7] = u * w; f[8] = v * v; f[9] = dTd; f[10] = V * u * ds; f[11] = V * w * ds; f[12] = ds; f[13] = T * w;
    f[14] = V * V * ds; f[15] = sqrtf(fabsf((float)T)) * u;
}

// the body-y specific force model above, one sample (om: the body rate)
static inline ins_real ts_ins_fy(const ins_real vb[3], const ins_real T_rl[2], const ins_real d_lr[2], const ins_real om[3]) {
    const float mu[11] = {5.172213114927561f, 0.9367291248371921f, 1.9711406829706868f, 7.495558353399894f,
        0.5685996976322275f, -0.0005798783606771564f, 16.936381069770125f, 0.7031227644026901f, -0.0030646339713548193f,
        0.057917980023367004f, -0.07584821296056952f};
    const float sd[11] = {2.5633340811507983f, 4.921537985439088f, 1.1600850712360502f, 2.7329957257149506f,
        0.3291648318282499f, 0.019814734126968825f, 14.956051139120474f, 13.975067391293534f, 0.5073749632774922f,
        0.5604751202509082f, 0.4144365540692796f};
    const signed char tt[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 2, -1}, {7, -1, -1}, {1, 2, 3}, {1, 2, 2}, {1, 3, -1}, {8, -1, -1}};
    const float c[8] = {-0.06663780378762182f, -0.34573058391437717f, -0.10704477563394263f, -0.03486167561427087f,
        0.01971022066146372f, -0.025131339172138493f, -0.0397230752361277f, -0.015875917352183428f};
    const ins_real u = vb[0], v = vb[1], w = vb[2];
    const ins_real raw[11] = {u, v, w, sqrtf((float)(u * u + v * v + w * w)), T_rl[0] + T_rl[1], T_rl[0] - T_rl[1],
                              d_lr[0] + d_lr[1], d_lr[0] - d_lr[1], om[0], om[1], om[2]};
    ins_real z[11], out = 0;
    for (int i = 0; i < 11; i++) {
        const ins_real zi = (raw[i] - mu[i]) / sd[i];
        z[i] = zi > 3 ? 3 : zi < -3 ? -3 : zi;
    }
    for (int k = 0; k < 8; k++) {
        ins_real f = c[k];
        for (int j = 0; j < 3; j++) if (tt[k][j] >= 0) f *= z[tt[k][j]];
        out += f;
    }
    return out;
}

typedef struct {
    TSInsParam p;                          // the noise the filter assumes
    ins_real pos[3], vel[3], q[4], bg[3], ba[3], wind[3];
    TSAeroModel am;
    int aero_on;                           // fuse the force model (ts_ins_aero): wind observable
    ins_real aero_sigma, wind_walk;        // its specific-force error (m/s^2); wind random walk (m/s/sqrt s)
    int aero_wind_only;                    // the force model corrects only the wind (its error can't tilt the attitude)
    ins_real acc_sum[3];                   // the accelerometer since the last aero update
    int n_acc;
    ins_real P[INS_N][INS_N];
    ins_real hp[INS_HIST][3], hv[INS_HIST][3];   // past estimates (the GPS delay)
    int head;
    ins_real om[3];                        // the last bias-corrected body rate
    // the predict's work space, here rather than on the stack: a flight controller's is 2 KB
    // (the Betaflight build reset in flight the first time the EKF ran with them local)
    ins_real scrT[INS_N][INS_N], scrU[INS_N][INS_N];
    ins_real scrH[3][INS_N], scrDx[INS_N], scrPH[INS_N], scrK[INS_N];   // the force-model update's (x, z, y)
    // a force-model / GPS update in parts (a flight controller spreads them over its loop):
    // the measurement, its noise and prediction between ts_ins_aero_begin / _jac / _update;
    // the GPS's correction between ts_ins_gps_part calls
    ins_real aero_z[3], aero_r[3], aero_h0[3], aero_u;   // (aero_u: the airflow over the nose, estimated)
    int aero_pending;
    ins_real pr_R[3][3], pr_f[3];          // the predict's attitude and specific force, for its covariance part
    ins_real scrGdx[INS_N];
} TSIns;

// start from an estimate (p, v, q) with these 1-sigma uncertainties
static void ts_ins_init(TSIns *e, const TSInsParam *p, const ins_real pos[3], const ins_real vel[3], const ins_real q[4],
                        ins_real sp, ins_real sv, ins_real sth) {
    memset(e, 0, sizeof(*e));
    e->p = *p;
    for (int i = 0; i < 3; i++) { e->pos[i] = pos[i]; e->vel[i] = vel[i]; }
    for (int i = 0; i < 4; i++) e->q[i] = q[i];
    const ins_real d[5] = {sp, sv, sth, p->gyro_bias_prior > 0 ? p->gyro_bias_prior : 2 * p->gyro_bias, 2 * p->acc_bias};
    for (int b = 0; b < 5; b++)
        for (int i = 0; i < 3; i++) e->P[3 * b + i][3 * b + i] = d[b] * d[b];
    for (int k = 0; k < INS_HIST; k++)
        for (int i = 0; i < 3; i++) { e->hp[k][i] = pos[i]; e->hv[k][i] = vel[i]; }
    e->head = 0;
    // the wind: unknown, a few m/s horizontally
    e->P[15][15] = e->P[17][17] = 9.0f;
    e->P[16][16] = 1.0f;
    e->aero_sigma = 1.0f;
    e->wind_walk = 0.3f;
#ifdef TS_INS_AERO_ALL
    e->aero_wind_only = 0;                 // (the full update: model error leaks into the attitude, 3-5 deg)
#else
    e->aero_wind_only = 1;
#endif
}

// out = F M for the predict's F (identity but for: p rows += dt v rows; v rows += Fv over th, ba;
// th rows = Ft th - dt bg)
TS_INS_HOT static void ins_fmul(ins_real M[INS_N][INS_N], ins_real out[INS_N][INS_N], ins_real dt,
                     const ins_real Fv[3][6], const ins_real Ft[3][3]) {
    for (int r = 0; r < INS_N; r++)
        for (int c = 0; c < INS_N; c++) out[r][c] = M[r][c];
    for (int i = 0; i < 3; i++)
        for (int c = 0; c < INS_N; c++) {
            out[i][c] = M[i][c] + dt * M[3 + i][c];
            ins_real v = M[3 + i][c], t = -dt * M[9 + i][c];
            for (int j = 0; j < 3; j++) {
                v += Fv[i][j] * M[6 + j][c] + Fv[i][3 + j] * M[12 + j][c];
                t += Ft[i][j] * M[6 + j][c];
            }
            out[3 + i][c] = v;
            out[6 + i][c] = t;
        }
}

// the IMU over one step dt
TS_INS_HOT static void ts_ins_predict_state(TSIns *e, const ins_real gyro[3], const ins_real acc[3], ins_real dt) {
    ins_real (*R)[3] = e->pr_R, om[3], *f = e->pr_f;
    for (int i = 0; i < 3; i++) { om[i] = gyro[i] - e->bg[i]; f[i] = acc[i] - e->ba[i]; e->om[i] = om[i]; }
    for (int i = 0; i < 3; i++) e->acc_sum[i] += acc[i];
    e->n_acc++;
    ins_qrot(e->q, R);
    ins_real a[3];
    for (int i = 0; i < 3; i++) a[i] = R[i][0] * f[0] + R[i][1] * f[1] + R[i][2] * f[2];
    a[1] -= (ins_real)INS_G;
    for (int i = 0; i < 3; i++) {
        e->pos[i] += e->vel[i] * dt + 0.5f * a[i] * dt * dt;
        e->vel[i] += a[i] * dt;
    }
    const ins_real th[3] = {om[0] * dt, om[1] * dt, om[2] * dt};
    ins_qrotvec(e->q, th);
}

// the predict's covariance in two parts: 0 T = F P (and its transpose), 1 F T^T, the noise, the history
TS_INS_HOT static void ts_ins_predict_cov(TSIns *e, ins_real dt, int part) {
    // covariance: F = I + A dt, blocks [p v th bg ba]:
    //   dp/dv = I; dv/dth = -R [f]x; dv/dba = -R; dth/dth = -[om]x; dth/dbg = -I
    // P <- F P F^T, F applied by its few non-identity blocks (a flight controller's budget)
    const ins_real (*R)[3] = (const ins_real (*)[3])e->pr_R, *f = e->pr_f, *om = e->om;
    ins_real Rf[3][3];                     // R [f]x
    const ins_real fx[3][3] = {{0, -f[2], f[1]}, {f[2], 0, -f[0]}, {-f[1], f[0], 0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Rf[i][j] = R[i][0] * fx[0][j] + R[i][1] * fx[1][j] + R[i][2] * fx[2][j];
    ins_real Fv[3][6], Ft[3][3];           // F's v rows over th, ba; its th rows over th
    const ins_real omx[3][3] = {{0, -om[2], om[1]}, {om[2], 0, -om[0]}, {-om[1], om[0], 0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            Fv[i][j] = -Rf[i][j] * dt;
            Fv[i][3 + j] = -R[i][j] * dt;
            Ft[i][j] = (i == j ? 1.0f : 0.0f) - omx[i][j] * dt;
        }
    ins_real (*T)[INS_N] = e->scrT, (*U)[INS_N] = e->scrU;
    if (part == 0) {
        ins_fmul(e->P, T, dt, Fv, Ft);     // T = F P
        for (int i = 0; i < INS_N; i++)    // U = F T^T = (T F^T)^T, symmetric
            for (int j = 0; j < INS_N; j++) U[i][j] = T[j][i];
        return;
    }
    ins_fmul(U, T, dt, Fv, Ft);
    for (int i = 0; i < INS_N; i++)
        for (int j = i; j < INS_N; j++) e->P[i][j] = e->P[j][i] = T[j][i];
    const ins_real qv = e->p.acc_noise * dt, qth = e->p.gyro_noise * dt;
    const ins_real qbg = 1e-5f * dt, qba = 1e-3f * dt;    // slow bias walks: the filter keeps listening
    for (int i = 0; i < 3; i++) {
        e->P[3 + i][3 + i] += qv * qv;
        e->P[6 + i][6 + i] += qth * qth;
        e->P[9 + i][9 + i] += qbg * qbg;
        e->P[12 + i][12 + i] += qba * qba;
        const ins_real qw = e->wind_walk * (i == 1 ? 0.3f : 1.0f);
        e->P[15 + i][15 + i] += qw * qw * dt;
    }
    e->head = (e->head + 1) % INS_HIST;
    for (int i = 0; i < 3; i++) { e->hp[e->head][i] = e->pos[i]; e->hv[e->head][i] = e->vel[i]; }
}

// the IMU predict: the states, then the covariance (a flight controller runs the parts apart)
static void ts_ins_predict(TSIns *e, const ins_real gyro[3], const ins_real acc[3], ins_real dt) {
    ts_ins_predict_state(e, gyro, acc, dt);
    ts_ins_predict_cov(e, dt, 0);
    ts_ins_predict_cov(e, dt, 1);
}

// apply an error-state correction; shift the stored past by the position / velocity part too
static void ts_ins_inject(TSIns *e, const ins_real *dx) {
    for (int i = 0; i < 3; i++) {
        e->pos[i] += dx[i];
        e->vel[i] += dx[3 + i];
        e->bg[i] += dx[9 + i];
        e->ba[i] += dx[12 + i];
        e->wind[i] += dx[15 + i];
    }
    ins_qrotvec(e->q, dx + 6);
    for (int h = 0; h < INS_HIST; h++)
        for (int i = 0; i < 3; i++) { e->hp[h][i] += dx[i]; e->hv[h][i] += dx[3 + i]; }
    for (int i = 0; i < INS_N; i++)
        for (int j = i + 1; j < INS_N; j++) e->P[i][j] = e->P[j][i] = 0.5f * (e->P[i][j] + e->P[j][i]);
}

// the force model's specific force (body x, z; y with fuse_y) at velocity v, attitude q, wind w,
// with the accel bias ba: what the accelerometer should read
TS_INS_HOT static void ts_ins_fpred(const TSIns *e, const ins_real v[3], const ins_real q[4], const ins_real w[3],
                         const ins_real ba[3], const ins_real rpm[2], const ins_real d_lr[2], ins_real out[3]) {
    const TSAeroModel *m = &e->am;
    ins_real R[3][3], va[3], vb[3];
    ins_qrot(q, R);
    for (int i = 0; i < 3; i++) va[i] = v[i] - w[i];
    for (int i = 0; i < 3; i++) vb[i] = R[0][i] * va[0] + R[1][i] * va[1] + R[2][i] * va[2];
    if (m->use_feat) {
        const ins_real T_rl[2] = {m->cT * rpm[0] * rpm[0], m->cT * rpm[1] * rpm[1]};
        ins_real f[INS_NF], ox = 0, oz = 0;
        ts_ins_feat(vb, T_rl, d_lr, f);
        for (int i = 0; i < INS_NF; i++) { ox += m->cx[i] * f[i]; oz += m->cz[i] * f[i]; }
        out[0] = ox + ba[0];
        out[1] = oz + ba[2];
        out[2] = m->fuse_y ? ts_ins_fy(vb, T_rl, d_lr, e->om) + ba[1] : ba[1];
        return;
    }
    const ins_real c = cosf((float)m->alpha0), s = sinf((float)m->alpha0);
    const ins_real ux = c * vb[0] + s * vb[2], uz = -s * vb[0] + c * vb[2];   // the zero-lift frame
    const ins_real U = sqrtf((float)(ux * ux + vb[1] * vb[1] + uz * uz));
    const ins_real TR = m->cT * rpm[0] * rpm[0], TL = m->cT * rpm[1] * rpm[1], T = TR + TL;
    const ins_real fx = m->kx * T - m->c_DV * U * ux;
    const ins_real fz = m->kz * T - m->c_LV * U * uz - m->c_dT * (TR * d_lr[1] + TL * d_lr[0])
                      - m->c_dV * U * ux * (d_lr[0] + d_lr[1]);
    out[0] = (c * fx - s * fz) / m->mass + ba[0];
    out[1] = (s * fx + c * fz) / m->mass + ba[2];
    out[2] = ba[1];
}

// fuse the force model: the accelerometer averaged since the last call against the
// model's prediction (body x and z), the Jacobian by finite differences over v, the
// attitude, the wind and the accel bias -- the wind becomes observable (ArduPilot EKF3's
// drag fusion, with this airframe's lift and thrust too); in parts: begin (the measurement, the
// prediction), the Jacobian's columns, each measurement's update, the correction
TS_INS_HOT static void ts_ins_aero_begin(TSIns *e, const ins_real rpm[2], const ins_real d_lr[2]) {
    e->aero_pending = 0;
    if (e->n_acc == 0) return;
    e->aero_z[0] = e->acc_sum[0] / e->n_acc;
    e->aero_z[1] = e->acc_sum[2] / e->n_acc;
    e->aero_z[2] = e->acc_sum[1] / e->n_acc;
    // the model's error per axis (fit_force.py's held-out residual: x 0.17, z 0.85 m/s^2, with margin)
    const ins_real sx = e->am.use_feat ? 0.3f : e->aero_sigma, sz = e->am.use_feat ? 1.0f : e->aero_sigma;
    const ins_real an = e->p.acc_noise * e->p.acc_noise / e->n_acc;
    e->aero_r[0] = sx * sx + an;
    e->aero_r[1] = sz * sz + an;
    e->aero_r[2] = TS_INS_Y_SIGMA * TS_INS_Y_SIGMA + an;
    e->acc_sum[0] = e->acc_sum[1] = e->acc_sum[2] = 0.0f;
    e->n_acc = 0;
    if (!e->aero_on) return;
    memset(e->scrH, 0, sizeof(e->scrH));
    ts_ins_fpred(e, e->vel, e->q, e->wind, e->ba, rpm, d_lr, e->aero_h0);
    {
        ins_real R[3][3];
        ins_qrot(e->q, R);
        e->aero_u = R[0][0] * (e->vel[0] - e->wind[0]) + R[1][0] * (e->vel[1] - e->wind[1]) + R[2][0] * (e->vel[2] - e->wind[2]);
    }
    e->aero_pending = 1;
}

// the Jacobian's columns for the axes [k0, k1) (3: all)
TS_INS_HOT static void ts_ins_aero_jac(TSIns *e, const ins_real rpm[2], const ins_real d_lr[2], int k0, int k1) {
    if (!e->aero_pending) return;
    ins_real (*H)[INS_N] = e->scrH;
    const ins_real *h0 = e->aero_h0;
    const ins_real eps = 1e-2f;
    for (int k = k0; k < k1; k++) {
        ins_real v[3] = {e->vel[0], e->vel[1], e->vel[2]}, w[3] = {e->wind[0], e->wind[1], e->wind[2]}, q[4];
        ins_real th[3] = {0, 0, 0}, h1[3];
        v[k] += eps;
        ts_ins_fpred(e, v, e->q, e->wind, e->ba, rpm, d_lr, h1);
        H[0][3 + k] = (h1[0] - h0[0]) / eps; H[1][3 + k] = (h1[1] - h0[1]) / eps; H[2][3 + k] = (h1[2] - h0[2]) / eps;
        w[k] += eps;
        ts_ins_fpred(e, e->vel, e->q, w, e->ba, rpm, d_lr, h1);
        H[0][15 + k] = (h1[0] - h0[0]) / eps; H[1][15 + k] = (h1[1] - h0[1]) / eps; H[2][15 + k] = (h1[2] - h0[2]) / eps;
        memcpy(q, e->q, sizeof(q));
        th[k] = eps;
        ins_qrotvec(q, th);
        ts_ins_fpred(e, e->vel, q, e->wind, e->ba, rpm, d_lr, h1);
        H[0][6 + k] = (h1[0] - h0[0]) / eps; H[1][6 + k] = (h1[1] - h0[1]) / eps; H[2][6 + k] = (h1[2] - h0[2]) / eps;
    }
}

// the update in parts: each measurement (body x, z; y: m 2 with fuse_y), then the correction
TS_INS_HOT static void ts_ins_aero_meas(TSIns *e, int m) {
    if (!e->aero_pending) return;
    if (m == 2 && (!e->am.fuse_y || e->aero_u < TS_INS_Y_VMIN)) return;   // (the y channel: in its fit's range)
    ins_real (*H)[INS_N] = e->scrH;
    const ins_real *h0 = e->aero_h0, *z = e->aero_z, *rr = e->aero_r;
    ins_real *dx = e->scrDx;
    if (m == 0) {
        H[0][12] = 1.0f;                    // the bias reads straight through
        H[1][14] = 1.0f;
        H[2][13] = 1.0f;
        memset(e->scrDx, 0, sizeof(e->scrDx));
    }
    const ins_real r = rr[m];
    ins_real *PH = e->scrPH, S = r, y = z[m] - h0[m];
    for (int i = 0; i < INS_N; i++) y -= H[m][i] * dx[i];
    for (int i = 0; i < INS_N; i++) {
        ins_real a = 0;
        for (int j = 0; j < INS_N; j++) a += e->P[i][j] * H[m][j];
        PH[i] = a;
    }
    for (int i = 0; i < INS_N; i++) S += H[m][i] * PH[i];
    if (y * y > 25.0f * S) return;          // a 5-sigma outlier (a stall the model doesn't know)
    if (e->aero_wind_only) {
        // a Schmidt-style update: the gain only on the wind; the others keep their covariance
        ins_real *K = e->scrK;
        for (int i = 0; i < INS_N; i++) K[i] = (i >= 15) ? PH[i] / S : 0.0f;
        for (int i = 0; i < INS_N; i++) dx[i] += K[i] * y;
        // P = (I - K H) P (I - K H)^T + K r K^T  (Joseph: K is not the optimal gain), which
        // with PH = P H^T and S = H PH + r is P - K PH^T - PH K^T + S K K^T
        for (int i = 0; i < INS_N; i++)
            for (int j = i; j < INS_N; j++)
                e->P[i][j] = e->P[j][i] = e->P[i][j] - K[i] * PH[j] - PH[i] * K[j] + S * K[i] * K[j];
        return;
    }
    for (int i = 0; i < INS_N; i++) dx[i] += PH[i] / S * y;
    for (int i = 0; i < INS_N; i++)
        for (int j = 0; j < INS_N; j++) e->P[i][j] -= PH[i] * PH[j] / S;
}

TS_INS_HOT static void ts_ins_aero_finish(TSIns *e) {
    if (!e->aero_pending) return;
    e->aero_pending = 0;
    ts_ins_inject(e, e->scrDx);
}

static void ts_ins_aero_update(TSIns *e) {
    ts_ins_aero_meas(e, 0);
    ts_ins_aero_meas(e, 1);
    ts_ins_aero_meas(e, 2);
    ts_ins_aero_finish(e);
}

// all of it at once
static void ts_ins_aero(TSIns *e, const ins_real rpm[2], const ins_real d_lr[2]) {
    ts_ins_aero_begin(e, rpm, d_lr);
    ts_ins_aero_jac(e, rpm, d_lr, 0, 3);
    ts_ins_aero_update(e);
}

TS_INS_HOT static void ts_ins_gps_part(TSIns *e, const ins_real gp[3], const ins_real gv[3], int m0, int m1) {
    const int k = (e->head - e->p.gps_delay + INS_HIST) % INS_HIST;
    ins_real *dx = e->scrGdx;
    if (m0 == 0) memset(e->scrGdx, 0, sizeof(e->scrGdx));
    for (int m = m0; m < m1; m++) {
        const int s = m;                   // state index: p 0..2, v 3..5
        const int ax = m % 3;
        ins_real r;
        if (m < 3) {
            const ins_real sd = ax == 1 ? e->p.gps_pv : e->p.gps_ph;
            r = sd * sd + e->p.gps_pw * e->p.gps_pw;
        } else {
            const ins_real sd = ax == 1 ? e->p.gps_vv : e->p.gps_vh;
            r = sd * sd;
        }
        const ins_real z = m < 3 ? gp[ax] : gv[ax];
        const ins_real hx = (m < 3 ? e->hp[k][ax] : e->hv[k][ax]) + dx[s];
        const ins_real S = e->P[s][s] + r;
        ins_real K[INS_N];
        for (int i = 0; i < INS_N; i++) K[i] = e->P[i][s] / S;
        const ins_real y = z - hx;
        for (int i = 0; i < INS_N; i++) dx[i] += K[i] * y;
        // P = (I - K H) P, symmetric
        ins_real row[INS_N];
        for (int j = 0; j < INS_N; j++) row[j] = e->P[s][j];
        for (int i = 0; i < INS_N; i++)
            for (int j = 0; j < INS_N; j++) e->P[i][j] -= K[i] * row[j];
    }
    if (m1 == 6) ts_ins_inject(e, dx);
}

// a GPS fix gps_delay steps old: the innovation against the estimate of then,
// the correction applied now (sequential scalar updates: no matrix inverse); in parts:
// the measurements [m0, m1) of p0 p1 p2 v0 v1 v2, the correction applied with the last
static void ts_ins_gps(TSIns *e, const ins_real gp[3], const ins_real gv[3]) {
    ts_ins_gps_part(e, gp, gv, 0, 6);
}

// the estimate in the plant's state layout (p, v, q, om; the rest from x_rest:
// the servo positions and rpm come from their own sensors)
static inline void ts_ins_state(const TSIns *e, const ins_x *x_rest, ins_x *xo) {
    for (int i = 0; i < 19; i++) xo[i] = x_rest[i];
    for (int i = 0; i < 3; i++) { xo[i] = e->pos[i]; xo[3 + i] = e->vel[i]; xo[10 + i] = e->om[i]; }
    for (int i = 0; i < 4; i++) xo[6 + i] = e->q[i];
}
