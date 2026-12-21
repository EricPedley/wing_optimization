// The INS of rnn_policy.c (Betaflight rnn-policy, the build flashed 2026-12-16, 5ffad350c): its
// estimator part, verbatim but for the force model's switch (replayAeroOn, from main.c).
typedef enum { INS_WAIT = 0, INS_HEADING = 2, INS_RUN = 3 } insPhase_e;   // (1 was the ground levelling)
static insPhase_e insPhase;
static TSIns ins;
static float xEst[RNN_NX];
static bool insSettled;
static uint16_t gpsStamp;
static timeMs_t gpsLastMs;
static gpsLocation_t geoOrigin;                       // the local frame's origin (the alignment's fix)
static float geoLonScale;
static bool geoSet;                                   // the local frame's origin is set (the first fix)
static bool insPredicted;                      // the predict ran, its second half is due
static timeMs_t insStartMs;

// the local frame (the estimator's world: x west, y up, z north -- right-handed, and in
// SITL the simulator's world, as Betaflight's attitude takes it) from GPS
#define GEO_M_PER_E7 0.01113195f                       // m per 1e-7 deg of latitude
static void geoToLocal(int32_t lat, int32_t lon, int32_t altCm, float p[3])
{
    p[0] = -(float)(lon - geoOrigin.lon) * GEO_M_PER_E7 * geoLonScale;
    p[1] = (float)(altCm - geoOrigin.altCm) * 0.01f;
    p[2] = (float)(lat - geoOrigin.lat) * GEO_M_PER_E7;
}

// A policy step's inputs, read once at its start: from the hardware (readInputs), or, in the
// self-test (rnnPolicySelftest), from a stream -- nothing past this point touches a sensor or the
// clock, so the self-test runs exactly the code that flies
// (naturally aligned, no inner padding: the same bytes on the FC and the PC -- not packed: a
// float at an odd address is a fault on the FC's FPU)
typedef struct {
    float dt;                    // s since the last step
    uint32_t ms;                 // the step's time
    float g[3], a[3];            // body rate (rad/s), specific force (m/s^2), aero body
    float rpm[2];                // R, L
    float servoUs[2];            // L, R: the elevon pulses last written
    int32_t lat, lon, altCm;     // a new good fix (gpsNew): position (1e-7 deg, cm) ...
    int16_t velNED[3];           //   ... velocity (cm/s)
    uint8_t armed, sw, gpsNew;   // armed; the RNN switch; a new fix
} rnnStepIn_t;
_Static_assert(sizeof(rnnStepIn_t) == 72, "rnnStepIn_t layout (sim/fc/rnn_selftest.py IN_FMT)");
static rnnStepIn_t in;
static void bfToAero(const float b[3], float a[3]) { a[0] = b[0]; a[1] = -b[1]; a[2] = -b[2]; }
static void rot2q(float R[3][3], float q[4])
{
    const float tr = R[0][0] + R[1][1] + R[2][2];
    if (tr > 0.0f) {
        const float s = sqrtf(tr + 1.0f) * 2.0f;
        q[0] = 0.25f * s; q[1] = (R[2][1] - R[1][2]) / s; q[2] = (R[0][2] - R[2][0]) / s; q[3] = (R[1][0] - R[0][1]) / s;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
        const float s = sqrtf(1.0f + R[0][0] - R[1][1] - R[2][2]) * 2.0f;
        q[0] = (R[2][1] - R[1][2]) / s; q[1] = 0.25f * s; q[2] = (R[0][1] + R[1][0]) / s; q[3] = (R[0][2] + R[2][0]) / s;
    } else if (R[1][1] > R[2][2]) {
        const float s = sqrtf(1.0f + R[1][1] - R[0][0] - R[2][2]) * 2.0f;
        q[0] = (R[0][2] - R[2][0]) / s; q[1] = (R[0][1] + R[1][0]) / s; q[2] = 0.25f * s; q[3] = (R[1][2] + R[2][1]) / s;
    } else {
        const float s = sqrtf(1.0f + R[2][2] - R[0][0] - R[1][1]) * 2.0f;
        q[0] = (R[1][0] - R[0][1]) / s; q[1] = (R[0][2] + R[2][0]) / s; q[2] = (R[1][2] + R[2][1]) / s; q[3] = 0.25f * s;
    }
}

// the attitude covariance: tilt st, heading sy (rad, about world up), world axes -> body
static void insAttitudeSigma(float st, float sy)
{
    float R[3][3];
    ins_qrot(ins.q, R);
    const float D[3] = {st * st, sy * sy, st * st};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            float v = 0.0f;
            for (int k = 0; k < 3; k++) v += R[k][i] * D[k] * R[k][j];
            ins.P[6 + i][6 + j] = v;
        }
}

static void insAeroModel(void)
{
#if defined(RNN_WIND_EST) && RNN_WIND_EST
    // the wind: the estimation force model (fit_force.py) fused every 20 ms in flight
    memset(&ins.am, 0, sizeof(ins.am));
    ins.am.use_feat = 1;
    for (int i = 0; i < INS_NF; i++) { ins.am.cx[i] = rnn_fmodel[i]; ins.am.cz[i] = rnn_fmodel[INS_NF + i]; }
    ins.am.cT = rnn_fmodel[2 * INS_NF];
    ins.am.fuse_y = 1;                       // the side force too, with the nose's airflow >= TS_INS_Y_VMIN (ts_ins_fy)
    ins.aero_on = replayAeroOn;           // (replay: the switch; the firmware sets 1)
#endif
}

// the filter's gyro-bias prior (rad/s per axis): the gyro is calibrated at arming, so ~0.1 deg/s
// is left, not ts_ins_default's 2 x 0.57 deg/s -- that let the nose-axis bias estimate, and the
// heading with it, wander 50-100 deg in a 100 s calm hover (0.2 deg/s: 12-14 deg; ts_ins.h)
#ifndef RNN_GB_PRIOR
#define RNN_GB_PRIOR 0.00349f
#endif

// --- the heading from an unknown start ------------------------------------------------
// With no magnetometer the heading is unobservable at rest and only weakly observable in a
// hover; an EKF started with a +-180 deg heading invents heading information once its gyro
// biases rotate the tilt errors into it (the linearization is invalid that far off), so
// the EKF waits.  Meanwhile a gravity-referenced AHRS (gyro + a slow pull of the tilt
// toward the accelerometer, heading free) integrates the horizontal acceleration, and the
// velocity change it predicts over 1 s windows is fitted to the GPS's (a rotation about
// the vertical, least squares with an 8 s memory): once the pilot's manoeuvres have
// excited it enough and the fit is consistent, the EKF starts on that heading.

static float ahrsQ[4];                       // aero body -> the AHRS's world (heading arbitrary)
static float haLastGp[3], haLastGv[3];

// The velocity-matching fit, for an attitude whose heading is in question (the AHRS's before
// the EKF starts, the EKF's after, as a check): the horizontal acceleration it implies,
// integrated in 20 ms bins, against the GPS's velocity change over 1 s windows
#define HF_BIN 5                             // steps per bin (20 ms)
#define HF_RING 64                           // bins kept (> 1 s + the GPS delay)
#define HF_DELAY 5                           // the GPS's latency in bins (ts_ins_default: 25 steps)
#define HF_WIN 50                            // the window (1 s)
typedef struct {
    float cum[HF_RING][2];                   // the running integral at each bin's end
    uint16_t bad[HF_RING];                   // the running count of steps off 1 g by > 4 m/s^2
    float acc[2];
    int nAcc, head, bins, badRun;
    float gv[11][2];                         // the last GPS horizontal velocities (10 Hz)
    int nv;
    float C, D, F, E, W;                     // forgetting sums: cross, dot, |g| |i|, |g|^2, excited windows
} headingFit_t;
static headingFit_t hfAhrs, hfEkf;
static bool headingConfirmed;                // the EKF's own fit has agreed with its heading

static void hfReset(headingFit_t *h)
{
    memset(h, 0, sizeof(*h));
}

// a step of the attitude R (body -> world) with the specific force a (body)
RNN_HOT static void hfStep(headingFit_t *h, float R[3][3], const float a[3], float dt)
{
    const float an = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (fabsf(an - 9.81f) > 4.0f) h->badRun++;
    for (int c = 0; c < 2; c++) {
        const int r = c == 0 ? 0 : 2;
        h->acc[c] += (R[r][0] * a[0] + R[r][1] * a[1] + R[r][2] * a[2]) * dt;
    }
    if (++h->nAcc < HF_BIN) return;
    const int nx = (h->head + 1) % HF_RING;
    for (int c = 0; c < 2; c++) h->cum[nx][c] = h->cum[h->head][c] + h->acc[c];
    h->bad[nx] = (uint16_t)h->badRun;
    h->head = nx;
    h->bins++;
    h->acc[0] = h->acc[1] = 0.0f;
    h->nAcc = 0;
}

// a GPS fix: the last window into the fit (unless a throw or a hard manoeuvre is in it: the
// attitude's tilt is not to be trusted there).  psi: the angle from the GPS's velocity change
// to the attitude's (x toward z), sigma ~ its noise; false until the fit has excitation
static bool hfFix(headingFit_t *h, const float gv[3], float *psi, float *sigma)
{
    for (int k = 10; k > 0; k--) { h->gv[k][0] = h->gv[k - 1][0]; h->gv[k][1] = h->gv[k - 1][1]; }
    h->gv[0][0] = gv[0]; h->gv[0][1] = gv[2];
    if (h->nv < 11) h->nv++;
    *psi = atan2f(h->C, h->D);
    *sigma = 0.3f / sqrtf(h->E + 1e-6f);
    if (h->nv < 11 || h->bins < HF_DELAY + HF_WIN + 1) return false;
    const int a = (h->head - HF_DELAY + 2 * HF_RING) % HF_RING, b = (h->head - HF_DELAY - HF_WIN + 2 * HF_RING) % HF_RING;
    const float lam = 0.9876f;               // exp(-0.1 s / 8 s)
    if (h->bad[a] == h->bad[b]) {
        const float gx = h->gv[0][0] - h->gv[10][0], gz = h->gv[0][1] - h->gv[10][1];
        const float ix = h->cum[a][0] - h->cum[b][0], iz = h->cum[a][1] - h->cum[b][1];
        const float g2 = gx * gx + gz * gz;
        h->C = lam * h->C + (gx * iz - gz * ix);
        h->D = lam * h->D + (gx * ix + gz * iz);
        h->F = lam * h->F + sqrtf(g2 * (ix * ix + iz * iz));
        h->E = lam * h->E + g2;
        h->W = lam * h->W + (g2 > 0.5f ? 1.0f : 0.0f);
    }
    *psi = atan2f(h->C, h->D);
    *sigma = 0.3f / sqrtf(h->E + 1e-6f);
    const float m = sqrtf(h->C * h->C + h->D * h->D);
    return h->E > 6.0f && h->W > 5.0f && m > 0.85f * h->F;   // (windows scatter ~15 deg: sigma is the accuracy)
}

// the AHRS starts at whatever attitude the accelerometer shows (hand-held, any angle: up taken
// as the specific force, the fast pull of ahrsStep corrects it), heading arbitrary
static timeMs_t ahrsStartMs;
static void ahrsStart(const float a[3])
{
    float up[3], n = 0.0f;
    for (int i = 0; i < 3; i++) { up[i] = a[i]; n += up[i] * up[i]; }
    n = sqrtf(n);
    if (n < 1.0f) { up[0] = 1.0f; up[1] = up[2] = 0.0f; n = 1.0f; }   // (free fall: nose up)
    for (int i = 0; i < 3; i++) up[i] /= n;
    // a horizontal body direction: the body axis least along up, made orthogonal to it
    int k = 0;
    for (int i = 1; i < 3; i++) if (fabsf(up[i]) < fabsf(up[k])) k = i;
    float e[3] = {0, 0, 0};
    e[k] = 1.0f;
    const float d = e[0] * up[0] + e[1] * up[1] + e[2] * up[2];
    float m = 0.0f;
    for (int i = 0; i < 3; i++) { e[i] -= d * up[i]; m += e[i] * e[i]; }
    m = sqrtf(m);
    for (int i = 0; i < 3; i++) e[i] /= m;
    // R (body -> world): its rows are the world axes in the body; x = e, y = up, z = x cross y
    float R[3][3];
    for (int i = 0; i < 3; i++) { R[0][i] = e[i]; R[1][i] = up[i]; }
    R[2][0] = e[1] * up[2] - e[2] * up[1];
    R[2][1] = e[2] * up[0] - e[0] * up[2];
    R[2][2] = e[0] * up[1] - e[1] * up[0];
    rot2q(R, ahrsQ);
    ahrsStartMs = in.ms;
    hfReset(&hfAhrs);
}

// one AHRS step: the gyro, plus a pull of the estimated up toward the measured specific force
// when it is near 1 g -- fast for the first 5 s (tau 0.5 s: the start's attitude is one sample
// of a hand-held airframe), then slow (tau ~3 s, within 1.5 m/s^2 of 1 g: a turn's or a
// manoeuvre's specific force is not gravity); the world horizontal acceleration into the ring
RNN_HOT static void ahrsStep(const float g[3], const float a[3], float dt)
{
    float R[3][3];
    ins_qrot(ahrsQ, R);
    float w[3] = {g[0], g[1], g[2]};
    const float an = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    const bool fast = cmp32(in.ms, ahrsStartMs) < 5000;
    if (fabsf(an - 9.81f) < (fast ? 3.0f : 1.5f)) {
        const float f[3] = {a[0] / an, a[1] / an, a[2] / an}, u[3] = {R[1][0], R[1][1], R[1][2]};
        const float kp = fast ? 2.0f : 0.3f;
        w[0] += kp * (f[1] * u[2] - f[2] * u[1]);
        w[1] += kp * (f[2] * u[0] - f[0] * u[2]);
        w[2] += kp * (f[0] * u[1] - f[1] * u[0]);
    }
    const float th[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
    ins_qrotvec(ahrsQ, th);
    // the fit only once the AHRS's tilt has settled (its fast phase over)
    if (!fast) hfStep(&hfAhrs, R, a, dt);
}

// the EKF starts: position / velocity from the last fix, the AHRS's attitude turned onto the
// fitted heading (a rotation about world up taking the AHRS world to the true one)
static void insStartHeading(float th, float sh)
{
    // the AHRS's version of the GPS's velocity change came out rotated by th (x toward z):
    // turn its attitude back onto the true world, q <- qy q, a rotation about world up by th
    // (SITL: the heading error goes from the AHRS's to the fit's residual)
    const float h = 0.5f * th;
    const float qy[4] = {cosf(h), 0.0f, sinf(h), 0.0f};
    float q[4];
    q[0] = qy[0] * ahrsQ[0] - qy[2] * ahrsQ[2];
    q[1] = qy[0] * ahrsQ[1] + qy[2] * ahrsQ[3];
    q[2] = qy[0] * ahrsQ[2] + qy[2] * ahrsQ[0];
    q[3] = qy[0] * ahrsQ[3] - qy[2] * ahrsQ[1];
    TSInsParam p;
    ts_ins_default(&p);
    p.gyro_bias_prior = RNN_GB_PRIOR;
    ts_ins_init(&ins, &p, haLastGp, haLastGv, q, 1.0f, 0.3f, 0.06f);
    insAeroModel();
    insAttitudeSigma(0.06f, sh);
    memset(windEst, 0, sizeof(windEst));
    insSettled = false;
    insStartMs = in.ms;
    hfReset(&hfEkf);
    headingConfirmed = false;
}

#if RNN_BUILTIN
// (SITL, rnnPolicyTestStart) from the true state, as the training env starts it: the
// converged filter
static void insStartTrue(void)
{
    // the local frame on the true one: the origin where the current fix puts the true position
    if (gpsGood()) {
        geoLonScale = cosf(gpsSol.llh.lat * 1e-7f * 0.0174532925f);
        geoOrigin.lat = gpsSol.llh.lat - lrintf(xNow[2] / GEO_M_PER_E7);
        geoOrigin.lon = gpsSol.llh.lon + lrintf(xNow[0] / (GEO_M_PER_E7 * geoLonScale));
        geoOrigin.altCm = gpsSol.llh.altCm - lrintf(xNow[1] * 100.0f);
        geoSet = true;
    }
    TSInsParam p;
    ts_ins_default(&p);
    p.gyro_bias_prior = RNN_GB_PRIOR;
    ts_ins_init(&ins, &p, xNow, xNow + 3, xNow + 6, 0.3f, 0.05f, 0.052f);
    insAeroModel();
    insAttitudeSigma(0.052f, 0.052f);
    memset(windEst, 0, sizeof(windEst));
    insSettled = true;
    insStartMs = in.ms;
    hfReset(&hfEkf);
    headingConfirmed = true;
    ts_ins_state(&ins, xNow, xEst);
}
#endif

// 1-sigma: horizontal position, heading (rad), horizontal wind
static void insSigmas(float *sp, float *sy, float *sw)
{
    float R[3][3];
    ins_qrot(ins.q, R);
    float v = 0.0f;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) v += R[1][i] * ins.P[6 + i][6 + j] * R[1][j];
    *sy = sqrtf(fmaxf(v, 0.0f));
    *sp = sqrtf(fmaxf(ins.P[0][0] + ins.P[2][2], 0.0f));
    *sw = sqrtf(fmaxf(ins.P[15][15] + ins.P[17][17], 0.0f));
}

// the estimate's heading error (rad, about world up) against the platform's true attitude (SITL)
static float yawErr(const float *q)
{
    float Re[3][3], Rt[3][3], d[3][3];
    ins_qrot(q, Re);
    ins_qrot(xNow + 6, Rt);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) d[i][j] = Re[i][0] * Rt[j][0] + Re[i][1] * Rt[j][1] + Re[i][2] * Rt[j][2];
    return atan2f(d[0][2] - d[2][0], d[0][0] + d[2][2]);
}

// settled: what the policy was trained to start from (a converged filter)
#define RNN_SETTLE_POS 1.5f            // m, horizontal 1-sigma
#define RNN_SETTLE_YAW 0.07f           // rad (4 deg)
#define RNN_SETTLE_MS 10000            // since the EKF started on the fitted heading
#define RNN_GPS_STALE_MS 500

static void elevonModel(float dt)
{
    for (int s = 0; s < 2; s++) {
        const float cmd = clipf((in.servoUs[s] - servoMid[s]) * rnnServoSign[s] * rnnServoDegPerUs, -RNN_EMAX, RNN_EMAX);
        const float rate = clipf((cmd - elevEst[s]) / RNN_SERVO_TAU, -RNN_SERVO_RATE, RNN_SERVO_RATE);
        elevEst[s] += rate * dt;
    }
}

// the estimator's first part: the start-up phases, then the IMU predict (insPredicted: it ran this
// step, the step's other estimator units follow)
static void insUpdate(float dt)
{
    insPredicted = false;
    elevonModel(dt);
    float g[3], a[3];
    if (insPhase == INS_WAIT) {
        // the AHRS from the moment the gyro is calibrated (on the ground at power-up), the airframe
        // at any angle; the GPS joins when it fixes
        if (gyroIsCalibrationComplete() && accIsCalibrationComplete()) {
            memcpy(g, in.g, sizeof(in.g)); memcpy(a, in.a, sizeof(in.a));
            ahrsStart(a);
            insPhase = INS_HEADING;
            status(SEV_INFO, "RNN: AHRS up, fly to find heading");
        }
        return;
    }
    if (insPhase == INS_HEADING) {
        memcpy(g, in.g, sizeof(in.g)); memcpy(a, in.a, sizeof(in.a));
        ahrsStep(g, a, dt);
        if (in.gpsNew) {
            if (!geoSet) {
                // the local frame's origin: the first fix
                geoOrigin.lat = in.lat; geoOrigin.lon = in.lon; geoOrigin.altCm = in.altCm;
                geoLonScale = cosf(in.lat * 1e-7f * 0.0174532925f);
                geoSet = true;
            }
            geoToLocal(in.lat, in.lon, in.altCm, haLastGp);
            haLastGv[0] = -in.velNED[1] * 0.01f;
            haLastGv[1] = -in.velNED[2] * 0.01f;
            haLastGv[2] = in.velNED[0] * 0.01f;
            gpsLastMs = in.ms;
            float th, sh;
            const bool ok = hfFix(&hfAhrs, haLastGv, &th, &sh) && sh < 0.12f;
            DEBUG_SET(DEBUG_RNN, 3, lrintf(yawErr(ahrsQ) * 572.958f));   // (SITL) the AHRS's heading error, deg x 10
            DEBUG_SET(DEBUG_RNN, 5, lrintf(sh * 572.958f));
            DEBUG_SET(DEBUG_RNN, 6, lrintf(th * 572.958f));
            if (ok) {
                insStartHeading(th, fmaxf(sh, 0.1f));
                insPhase = INS_RUN;
                status(SEV_INFO, "RNN: heading found, INS running");
            }
        }
        return;
    }
    memcpy(g, in.g, sizeof(in.g)); memcpy(a, in.a, sizeof(in.a));
    ts_ins_predict_state(&ins, g, a, dt);
    insPredicted = true;
}

// the predict's covariance, parts 0 and 1 (each its own unit)
static void insPredictCov(int part, float dt)
{
    if (insPredicted) ts_ins_predict_cov(&ins, dt, part);
}

// the heading check's fit on the EKF's attitude, after the predict (its own unit)
static void insHfStep(float dt)
{
    if (!insPredicted) return;
    float R[3][3], a[3];
    memcpy(a, in.a, sizeof(in.a));
    ins_qrot(ins.q, R);
    hfStep(&hfEkf, R, a, dt);
}

// the GPS fix into the running EKF, a measurement per part (p0 p1 p2 v0 v1 v2), then the heading check
static float gpsGp[3], gpsGv[3];

static bool gpsDue(void) { return insPhase == INS_RUN && insPredicted && in.gpsNew; }

static void insGpsPart(int m0, int m1)
{
    if (!gpsDue()) return;
    if (m0 == 0) {
        geoToLocal(in.lat, in.lon, in.altCm, gpsGp);
        gpsGv[0] = -in.velNED[1] * 0.01f;
        gpsGv[1] = -in.velNED[2] * 0.01f;
        gpsGv[2] = in.velNED[0] * 0.01f;
    }
    ts_ins_gps_part(&ins, gpsGp, gpsGv, m0, m1);
    if (m1 == 6) gpsLastMs = in.ms;
}

static void insHeadingCheck(void)
{
    if (!gpsDue()) return;
    // the heading check: the EKF's own attitude through the velocity-matching fit -- an EKF
    // started on a wrong heading does not recover (and its sigma says it is fine), so a
    // disagreement sends it back to the heading search
    float psi, sp;
    if (hfFix(&hfEkf, gpsGv, &psi, &sp)) {
        if (fabsf(psi) < 0.17f) {
            headingConfirmed = true;
        } else if (fabsf(psi) > 0.35f) {
            memcpy(ahrsQ, ins.q, sizeof(ahrsQ));         // its tilt is good: no fast phase
            ahrsStartMs = in.ms - 5000;
            hfReset(&hfAhrs);
            insPhase = INS_HEADING;
            insSettled = false;
            headingConfirmed = false;
            status(SEV_WARNING, "RNN: heading lost, refitting");
            insPredicted = false;
        }
    }
}

// the force model (every 20 ms) in parts: 0 the measurement and the prediction, 1-3 the
// Jacobian's columns, 4-5 each measurement's update, 6 the correction
static bool aeroStep;                          // this step reached the force model's turn

static void insAeroPart(int part)
{
    if (!insPredicted) return;
    const float rpm[2] = {in.rpm[0], in.rpm[1]};
    if (part == 0) {
        // (not on a GPS step: the GPS update's units, the force model's and the network's together
        // overran the step's slices -- a burst every 25th engaged step on the FC; one step later it
        // averages 6 samples)
        aeroStep = ins.n_acc >= 5 && !gpsDue();
        if (!aeroStep) return;
        // the force model holds in flight: armed, both props turning
        const bool flying = in.armed && rpm[0] > 0.4f * RNN_RPM_TRIM_R && rpm[1] > 0.4f * RNN_RPM_TRIM_L;
        if (flying) {
            ts_ins_aero_begin(&ins, rpm, elevEst);
        } else {
            memset(ins.acc_sum, 0, sizeof(ins.acc_sum));
            ins.n_acc = 0;
            ins.aero_pending = 0;
        }
    } else if (part <= 3) {
        ts_ins_aero_jac(&ins, rpm, elevEst, part - 1, part);
    } else if (part <= 6) {
        ts_ins_aero_meas(&ins, part - 4);    // body x, z, y
    } else {
        ts_ins_aero_finish(&ins);
#if defined(RNN_WIND_EST) && RNN_WIND_EST
        if (aeroStep) memcpy(windEst, ins.wind, sizeof(windEst));
#endif
        aeroStep = false;
    }
}

// the estimate in the plant's layout, its sigmas and the settled flag (RUN only), before the
// network: the GPS fix and the force model come after it (the policy sees them a step later)
static void insUpdateRest(void)
{
    if (!insPredicted) return;
    float rpm[2] = {in.rpm[0], in.rpm[1]};
    float xr[RNN_NX];
    memcpy(xr, xNow, sizeof(xr));
    xr[13] = elevEst[0]; xr[14] = elevEst[1];
    xr[15] = rpm[0]; xr[16] = rpm[1];
    ts_ins_state(&ins, xr, xEst);
    float sp, sy, sw;
    insSigmas(&sp, &sy, &sw);
    // settled: in below the thresholds, out above twice them (in a steady hover the heading
    // is barely observable and its sigma creeps up; the policy's first manoeuvres pull it back
    // in).  The wind estimate needn't have converged: the training env starts it at 3 m/s
    (void)sw;
    const bool fresh = cmp32(in.ms, gpsLastMs) < RNN_GPS_STALE_MS;
    const float k = insSettled ? 2.0f : 1.0f;
    const bool settled = fresh && sp < k * RNN_SETTLE_POS && sy < k * RNN_SETTLE_YAW && headingConfirmed
        && cmp32(in.ms, insStartMs) > RNN_SETTLE_MS;
    if (!active) {
        // the filter's own 1-sigmas while the policy is off: heading deg x 10, position cm
        DEBUG_SET(DEBUG_RNN, 5, lrintf(sy * 572.958f));
        DEBUG_SET(DEBUG_RNN, 6, lrintf(sp * 100.0f));
    }
    if (settled != insSettled) status(settled ? SEV_INFO : SEV_WARNING, settled ? "RNN: INS settled" : "RNN: INS not settled");
    insSettled = settled;
}

bool rnnPolicyInsSettled(void) { return insPhase == INS_RUN && insSettled; }
