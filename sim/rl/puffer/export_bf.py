"""Export a PufferLib tailsitter policy for Betaflight (flight/rnn_policy.c):
the MinGRU weights, the planned lap the policy tracks (the env's own
reference, read from tailsitter.dat by the env's loader) and the observation /
action constants, as rnn_policy_data.{h,c}.

    PYTHONPATH=. uv run python -m sim.rl.puffer.export_bf POLICY.bin OUTDIR \
        [--kind trackwf] [--hidden 256 --layers 2]

--kind picks the interface the policy was trained with (as wind_stress.py):
  track    the reference on the clock, 52 observations
  trackf   path following: the reference re-phased to the airframe (ref_sync)
  trackw / trackwf   ... with the oracle wind observation (64; SITL has no wind,
           so the firmware feeds zeros, which is the truth there)
"""

import argparse
import os
import subprocess
import tempfile

import numpy as np

from sim.rl.puffer import bench as B

DUMP_C = r"""
#include "ts_core.h"
#include <stdio.h>
int main(int argc, char **argv) {
    TSModel *m = ts_load(argv[1]);
    FILE *f = fopen(argv[2], "wb");
    double h[5] = {m->n_ref, m->ctrl_dt, m->emax, m->trim_x[15], m->trim_x[16]};
    fwrite(h, sizeof(double), 5, f);
    fwrite(m->ref_pva, sizeof(double), 9 * m->n_ref, f);
    fwrite(m->ref_R, sizeof(double), 9 * m->n_ref, f);
    fwrite(m->ref_u, sizeof(double), 4 * m->n_ref, f);
    double pwm_min = TS_PWM_MIN;
    fwrite(&pwm_min, sizeof(double), 1, f);
    fclose(f);
    return 0;
}
"""


WP_DUMP_C = r"""
#include "ts_wp.h"
#include <stdio.h>
int main(int argc, char **argv) {
    TSModel *m = ts_load(argv[1]);
    WPSet *w = wp_load(argv[1]);
    FILE *f = fopen(argv[2], "wb");
    double h[8] = {w->n, m->ctrl_dt, m->emax, m->trim_x[15], m->trim_x[16], TS_PWM_MIN_WP, m->servo_tau, m->servo_rate};
    fwrite(h, sizeof(double), 8, f);
    fwrite(m->trim_u, sizeof(double), 4, f);
    for (int i = 0; i < w->n; i++) {
        fwrite(w->p[i], sizeof(double), 3, f);
        fwrite(w->nrm[i], sizeof(double), 3, f);
        fwrite(&w->v[i], sizeof(double), 1, f);
    }
    fclose(f);
    return 0;
}
"""


def load_gates(data=B.DATA):
    """The waypoint env's gates (ts_wp.h's loader: positions, plane normals, nominal speeds) and constants."""
    with tempfile.TemporaryDirectory() as tmp:
        src, exe, out = (os.path.join(tmp, n) for n in ("dump.c", "dump", "wp.bin"))
        with open(src, "w") as f:
            f.write(WP_DUMP_C.replace("TS_PWM_MIN_WP", "0.05"))
        subprocess.check_call(["gcc", "-O1", "-I", os.path.join(B.PUFFER5, "ocean/tailsitter"), "-o", exe, src, "-lm"])
        subprocess.check_call([exe, data, out])
        a = np.fromfile(out, np.float64)
    n = int(a[0])
    g = a[12:12 + 7 * n].reshape(n, 7)
    return dict(n=n, ctrl_dt=a[1], emax=a[2], rpm_trim=a[3:5], pwm_min=a[5], servo_tau=a[6], servo_rate=a[7], trim_u=a[8:12],
                p=g[:, 0:3], nrm=g[:, 3:6], v=g[:, 6])


def load_fmodel(data=B.DATA):
    """tailsitter.dat's fmodel record (fit_force.py), or zeros."""
    import struct
    d = open(data, "rb").read()
    o = 0
    while o < len(d):
        n = struct.unpack("<i", d[o:o + 4])[0]
        nm = d[o + 4:o + 4 + n].decode()
        c = struct.unpack("<i", d[o + 4 + n:o + 8 + n])[0]
        if nm == "fmodel":
            return np.frombuffer(d[o + 8 + n:o + 8 + n + 8 * c], "<f8")
        o += 8 + n + 8 * c
    return np.zeros(33)


def load_reference(data=B.DATA):
    """The env's reference as it loads it: n_ref, ctrl_dt, emax, rpm trims, pva, R, u, PWM floor."""
    with tempfile.TemporaryDirectory() as tmp:
        src, exe, out = (os.path.join(tmp, n) for n in ("dump.c", "dump", "ref.bin"))
        with open(src, "w") as f:
            f.write(DUMP_C)
        subprocess.check_call(["gcc", "-O1", "-I", os.path.join(B.PUFFER5, "ocean/tailsitter"), "-o", exe, src, "-lm"])
        subprocess.check_call([exe, data, out])
        a = np.fromfile(out, np.float64)
    n = int(a[0])
    o = 5
    pva = a[o:o + 9 * n].reshape(n, 9); o += 9 * n
    R = a[o:o + 9 * n].reshape(n, 9); o += 9 * n
    u = a[o:o + 4 * n].reshape(n, 4); o += 4 * n
    return dict(n=n, ctrl_dt=a[1], emax=a[2], rpm_trim=a[3:5], pva=pva, R=R, u=u, pwm_min=a[o])


def cf(v):
    """A C float literal (always with an exponent: `45f` is not one)."""
    return f"{float(v):.9e}f"


def c_array(name, a, per_line=8):
    a = np.asarray(a, np.float32).ravel()
    rows = [", ".join(cf(v) for v in a[i:i + per_line]) for i in range(0, len(a), per_line)]
    return f"const float {name}[{len(a)}] = {{\n  " + ",\n  ".join(rows) + "\n};\n"


def c_int8(name, a, per_line=24):
    """(4-aligned: the FC reads them a word -- four weights -- at a time: SMLAD)"""
    a = np.asarray(a, np.int8).ravel()
    rows = [", ".join(str(int(v)) for v in a[i:i + per_line]) for i in range(0, len(a), per_line)]
    return f"const int8_t {name}[{len(a)}] __attribute__((aligned(4))) = {{\n  " + ",\n  ".join(rows) + "\n};\n"


def quant_rows(W):
    """Per-row symmetric int8: (q, scale), W ~ q * scale[:, None]."""
    W = np.asarray(W, np.float64)
    sc = np.abs(W).max(1) / 127.0 + 1e-12
    return np.clip(np.round(W / sc[:, None]), -127, 127).astype(np.int8), sc


def weight_arrays(pi, int8):
    """The network's weight arrays: float, or int8 with per-row scales (RNN_INT8)."""
    if not int8:
        return (c_array("rnn_We", pi.We) + c_array("rnn_Wl", np.concatenate([w.ravel() for w in pi.Wl]))
                + c_array("rnn_Wd", pi.Wd))
    out = ""
    for name, W in (("rnn_We", pi.We), ("rnn_Wl", np.concatenate(pi.Wl, 0)), ("rnn_Wd", pi.Wd)):
        q, sc = quant_rows(W)
        if name == "rnn_We":
            # the encoder's rows padded with zeros to whole words (RNN_OBS_PAD): SMLAD as the layers
            q = np.pad(q, ((0, 0), (0, -q.shape[1] % 4)))
        out += c_int8(name, q) + c_array(name + "_s", sc)
    return out


def weight_decls(int8):
    if not int8:
        return """#define RNN_INT8 0
extern const float rnn_We[RNN_HIDDEN * RNN_OBS];
extern const float rnn_Wl[RNN_LAYERS * 3 * RNN_HIDDEN * RNN_HIDDEN];
extern const float rnn_Wd[(RNN_ACT + 1) * RNN_HIDDEN];
"""
    return """#define RNN_INT8 1        /* int8 weights, a float scale per output row (the FC's flash) */
#include <stdint.h>
#define RNN_OBS_PAD ((RNN_OBS + 3) & ~3)   /* the encoder's rows, zero-padded to whole words */
extern const int8_t rnn_We[RNN_HIDDEN * RNN_OBS_PAD];
extern const float rnn_We_s[RNN_HIDDEN];
extern const int8_t rnn_Wl[RNN_LAYERS * 3 * RNN_HIDDEN * RNN_HIDDEN];
extern const float rnn_Wl_s[RNN_LAYERS * 3 * RNN_HIDDEN];
extern const int8_t rnn_Wd[(RNN_ACT + 1) * RNN_HIDDEN];
extern const float rnn_Wd_s[RNN_ACT + 1];
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("outdir")
    ap.add_argument("--kind", default="trackwf", choices=("track", "trackf", "trackw", "trackwf", "wp"))
    ap.add_argument("--ins", action="store_true", help="the policy flies on the GPS-aided INS (ts_ins.h, copied "
                    "into the firmware): Betaflight's gyro / accel + the platform's GPS fixes; oracle wind zeros")
    ap.add_argument("--wind-est", action="store_true", help="with --ins: the INS estimates the wind (the fmodel "
                    "record's force model, fit_force.py) and the wind observation is its estimate")
    ap.add_argument("--int8", action="store_true", help="(wp) int8 weights with per-row scales: a quarter of the flash")
    ap.add_argument("--nospeed", action="store_true", help="(wp) the policy has no gate speeds in its observation "
                    "(PufferLib5 WP_NOSPEED: the gate-racing TS_GATE policies)")
    ap.add_argument("--fine", action="store_true", help="(wp, with --wind-est) the next gate's body offset again after "
                    "the wind, tanh(offset / 2 m) (PufferLib5 WP_FINE: 3 more inputs)")
    ap.add_argument("--decim", type=int, default=1, help="(wp) the policy decides every this many 4 ms steps, holding "
                    "its action between (TS_GATE: 2, 125 Hz); the INS and the gates still step every 4 ms")
    ap.add_argument("--joint", action="store_true", help="(wp) the joint policy (PufferLib5 TS_MANUAL + TS_GATE): acro "
                    "on the pilot's sticks or the gates, a 26-input manual part before the gate part (RNN ACRO switch)")
    ap.add_argument("--bc-cols", type=int, default=0, help="(joint) trailing observation columns in the file the policy "
                    "never reads (TS_BC_OBS: the teachers'), dropped")
    ap.add_argument("--man-diff", type=float, default=0.47, help="(joint) acro: the motors' difference range (MAN_DIFF)")
    ap.add_argument("--man-out-lpf", type=float, default=40.0, help="(joint) acro: the elevon commands' low-pass, Hz (MAN_OUT_LPF)")
    ap.add_argument("--man-acc-lpf", type=float, default=10.0, help="(joint) acro: the specific force input's low-pass, Hz (MAN_ACC_LPF)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--act-el", type=float, default=29.334247056394815)
    ap.add_argument("--act-pwm", type=float, default=0.4286837081424892)
    ap.add_argument("--s-act-el", type=float, default=45.0, help="wp: the student's elevon range about the trim")
    ap.add_argument("--s-act-pwm", type=float, default=0.64)
    a = ap.parse_args()
    if a.kind == "wp":
        return export_wp(a)
    wind = a.kind.startswith("trackw")
    follow = a.kind in ("trackf", "trackwf")
    n_obs = 64 if wind else 52
    pi = B.MinGRUPolicy(a.policy, n_obs, 4, a.hidden, a.layers)
    ref = load_reference()
    name = os.path.basename(a.policy)
    hdr = f"""#pragma once
/* generated by flap_simulation sim/rl/puffer/export_bf.py from {name} ({a.kind}) */
#define RNN_OBS {n_obs}
#define RNN_ACT 4
#define RNN_HIDDEN {a.hidden}
#define RNN_LAYERS {a.layers}
#define RNN_WIND_OBS {int(wind)}
#define RNN_FOLLOW {int(follow)}      /* the reference advanced per step from engage */
#define RNN_SYNC {int(follow)}        /* ... and re-phased to the airframe's progress */
#define RNN_INS {int(a.ins)}         /* the observation from the GPS-aided INS (flight/ts_ins.h), not the platform's state */
#define RNN_WIND_EST {int(a.wind_est)}    /* the INS estimates the wind (rnn_fmodel); the wind observation is it */
extern const float rnn_fmodel[33];             /* the estimation force model: 16 x, 16 z coefficients, cT */
#define RNN_NREF {ref['n']}
#define RNN_DT_US {round(ref['ctrl_dt'] * 1e6)}
#define RNN_ACT_EL {cf(a.act_el)}
#define RNN_ACT_PWM {cf(a.act_pwm)}
#define RNN_EMAX {cf(ref['emax'])}
#define RNN_PWM_MIN {cf(ref['pwm_min'])}
#define RNN_RPM_TRIM_R {cf(ref['rpm_trim'][0])}
#define RNN_RPM_TRIM_L {cf(ref['rpm_trim'][1])}
extern const float rnn_We[RNN_HIDDEN * RNN_OBS];                    /* encoder (H, obs) */
extern const float rnn_Wl[RNN_LAYERS * 3 * RNN_HIDDEN * RNN_HIDDEN]; /* MinGRU layers (3H, H) */
extern const float rnn_Wd[(RNN_ACT + 1) * RNN_HIDDEN];              /* decoder: means, value */
extern const float rnn_ref_pva[RNN_NREF * 9];   /* position, velocity, acceleration (world, y up) */
extern const float rnn_ref_R[RNN_NREF * 9];     /* attitude, row-major body (aero) -> world */
extern const float rnn_ref_u[RNN_NREF * 4];     /* feedforward: elevon L, R deg; PWM R, L */
"""
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "rnn_policy_data.h"), "w") as f:
        f.write(hdr)
    with open(os.path.join(a.outdir, "rnn_policy_data.c"), "w") as f:
        f.write(f"/* generated by flap_simulation sim/rl/puffer/export_bf.py from {name} ({a.kind}) */\n")
        f.write('#include "flight/rnn_policy_data.h"\n')
        f.write(c_array("rnn_We", pi.We))
        f.write(c_array("rnn_Wl", np.concatenate([w.ravel() for w in pi.Wl])))
        f.write(c_array("rnn_Wd", pi.Wd))
        f.write(c_array("rnn_ref_pva", ref["pva"]))
        f.write(c_array("rnn_ref_R", ref["R"]))
        f.write(c_array("rnn_ref_u", ref["u"]))
        f.write(c_array("rnn_fmodel", load_fmodel()))
    import shutil
    shutil.copy(os.path.join(B.PUFFER5, "ocean/tailsitter/ts_ins.h"), os.path.join(a.outdir, "ts_ins.h"))
    n_par = pi.We.size + sum(w.size for w in pi.Wl) + pi.Wd.size
    print(f"wrote {a.outdir}/rnn_policy_data.{{h,c}}: {n_par} weights, {ref['n']} reference samples "
          f"({ref['n'] * ref['ctrl_dt']:.2f} s lap), {n_obs} observations, follow={follow}")


def export_wp(a):
    """The waypoint student: the gates instead of the lap (no reference table)."""
    import shutil
    n_obs = (45 if a.wind_est else 42) - (3 if a.nospeed else 0) + (3 if a.fine else 0)
    n_man = 26 if a.joint else 0
    n_obs += n_man
    pi = B.MinGRUPolicy(a.policy, n_obs + a.bc_cols, 4, a.hidden, a.layers)
    pi.We = pi.We[:, :n_obs]
    joint = f"""#define RNN_JOINT 1             /* acro (RNN ACRO) or the gates: the manual part first */
#define RNN_MAN_OBS {n_man}
#define RNN_MAN_EL {cf(a.s_act_el)}      /* acro: the elevons' range about the trim */
#define RNN_MAN_DIFF {cf(a.man_diff)}    /* acro: the motors' difference range (the throttle the stick's) */
#define RNN_MAN_OUT_LPF {cf(a.man_out_lpf)}   /* acro: the elevon commands' low-pass (Hz) */
#define RNN_MAN_ACC_LPF {cf(a.man_acc_lpf)}   /* acro: the specific force input's low-pass (Hz) */
""" if a.joint else ""
    kind = "joint" if a.joint else "wp"
    g = load_gates()
    name = os.path.basename(a.policy)
    hdr = f"""#pragma once
/* generated by flap_simulation sim/rl/puffer/export_bf.py from {name} ({kind}) */
{joint}#define RNN_WP 1                /* the waypoint student: the next RNN_WP_K gates, no reference trajectory */
#define RNN_WP_K 3
#define RNN_WP_NOSPEED {int(a.nospeed)}        /* 1: no gate speeds in the observation */
#define RNN_WP_FINE {int(a.fine)}           /* 1: the next gate's offset again, tanh(/2 m), after the wind */
#define RNN_DECIM {a.decim}             /* the network decides every this many steps, its action held between */
#define RNN_OBS {n_obs}
#define RNN_ACT 4
#define RNN_HIDDEN {a.hidden}
#define RNN_LAYERS {a.layers}
#define RNN_WIND_OBS 0
#define RNN_FOLLOW 0
#define RNN_SYNC 0
#define RNN_INS {int(a.ins)}         /* the observation from the GPS-aided INS (flight/ts_ins.h), not the platform's state */
#define RNN_WIND_EST {int(a.wind_est)}    /* the INS estimates the wind (rnn_fmodel); the student sees it (+3 obs) */
extern const float rnn_fmodel[33];
#define RNN_NWP {g['n']}               /* waypoints: 0 the start (hover), the last on it; gates 1 .. RNN_NWP - 1 */
#define RNN_DT_US {round(g['ctrl_dt'] * 1e6)}
#define RNN_ACT_EL {cf(a.s_act_el)}      /* about the hover trim */
#define RNN_ACT_PWM {cf(a.s_act_pwm)}
#define RNN_EMAX {cf(g['emax'])}
#define RNN_PWM_MIN {cf(g['pwm_min'])}
#define RNN_RPM_TRIM_R {cf(g['rpm_trim'][0])}
#define RNN_RPM_TRIM_L {cf(g['rpm_trim'][1])}
#define RNN_SERVO_TAU {cf(g['servo_tau'])}    /* the plant's servo: first-order lag (s) ... */
#define RNN_SERVO_RATE {cf(g['servo_rate'])}   /* ... slew limited (deg/s): the firmware's elevon estimate */
{weight_decls(a.int8)}extern const float rnn_trim_u[4];               /* the hover trim: elevon L, R deg; PWM R, L */
extern const float rnn_wp_p[RNN_NWP * 3];       /* gate positions (world, y up) */
extern const float rnn_wp_nrm[RNN_NWP * 3];     /* gate plane normals (the direction of travel) */
extern const float rnn_wp_v[RNN_NWP];           /* the plan's nominal speed into each */
"""
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "rnn_policy_data.h"), "w") as f:
        f.write(hdr)
    with open(os.path.join(a.outdir, "rnn_policy_data.c"), "w") as f:
        f.write(f"/* generated by flap_simulation sim/rl/puffer/export_bf.py from {name} ({kind}) */\n")
        f.write('#include "flight/rnn_policy_data.h"\n')
        f.write(weight_arrays(pi, a.int8))
        f.write(c_array("rnn_trim_u", g["trim_u"]))
        f.write(c_array("rnn_wp_p", g["p"]))
        f.write(c_array("rnn_wp_nrm", g["nrm"]))
        f.write(c_array("rnn_wp_v", g["v"]))
        f.write(c_array("rnn_fmodel", load_fmodel()))
    shutil.copy(os.path.join(B.PUFFER5, "ocean/tailsitter/ts_ins.h"), os.path.join(a.outdir, "ts_ins.h"))
    n_par = pi.We.size + sum(w.size for w in pi.Wl) + pi.Wd.size
    nbytes = (1 if a.int8 else 4) * n_par + 4 * (4 + 7 * g["n"])
    print(f"wrote {a.outdir}/rnn_policy_data.{{h,c}}: {n_par} weights, {g['n']} waypoints, "
          f"{nbytes / 1024:.0f} KB of data ({kind}, {n_obs} observations)")


if __name__ == "__main__":
    main()
