"""Parity of the joint policy's Betaflight port (flight/rnn_policy.c with
export_bf --joint data, built for the host with RNN_HOST_TEST) with PufferLib's
joint env (ocean/tailsitter ts_manual.cuh man_obs / man_input under MAN_NOGPS
+ MAN_GYRO, tailsitter.cu man_obs_all) and the float MinGRU:

  acro       smooth random inputs (gyro, the AHRS's up, the specific force,
             the stick setpoints, throttle, rpm) through both: the observation
             and the plant input step by step (the port's int8 weights: the
             input's error is their quantization)
  waypoints  the manual part zero but the one-hot; the gate part against the
             gate racer's port (--ref-src: a src/main with the non-joint data)
             on the same states

    PYTHONPATH=. uv run python -m sim.rl.puffer.check_bf_joint POLICY.bin JOINT_SRC_MAIN \\
        --hidden 96 [--bc-cols 5] [--ref-src BF_SRC_MAIN]
"""

import argparse
import ctypes
import os
import re
import subprocess
import tempfile

import numpy as np

D2R = np.pi / 180.0


def build(src_main, tag):
    so = os.path.join(tempfile.gettempdir(), f"librnn_{tag}_{os.getpid()}.so")
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-Wl,-Bsymbolic", "-DRNN_HOST_TEST", "-I", src_main,
                           "-o", so, os.path.join(src_main, "flight/rnn_policy.c"),
                           os.path.join(src_main, "flight/rnn_policy_data.c"), "-lm"])
    lib = ctypes.CDLL(so, mode=os.RTLD_LOCAL)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.rnnPolicyReset.argtypes = [fp]
    lib.rnnPolicyStep.argtypes = [fp, fp]
    lib.rnnPolicyObs.restype = fp
    return lib


def fptr(a):
    return np.ascontiguousarray(a, np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def defines(src_main):
    d = {}
    for line in open(os.path.join(src_main, "flight/rnn_policy_data.h")):
        m = re.match(r"#define (RNN_\w+) ([-0-9.e+]+)f?\b", line)
        if m:
            d[m.group(1)] = float(m.group(2))
    return d


def load_policy(path, n_obs, bc_cols, hidden, layers=2, act=4):
    """PufferLib's saved float weights (bench.MinGRUPolicy's layout), the encoder's trailing columns dropped."""
    w = np.fromfile(path, np.float32)
    shapes = [(hidden, n_obs + bc_cols), (act + 1, hidden), (act,)] + [(3 * hidden, hidden)] * layers
    out, off = [], 0
    for s in shapes:
        off = (off + 3) // 4 * 4
        n = int(np.prod(s))
        out.append(w[off:off + n].reshape(s).astype(np.float64))
        off += n
    assert off == len(w), (off, len(w))
    return dict(We=out[0][:, :n_obs], Wd=out[1], Wl=out[3:], H=hidden)


def mingru_mean(p, h, o):
    """The action means (pre-squash) and the new states."""
    x = p["We"] @ o
    H = p["H"]
    h = h.copy()
    for i, W in enumerate(p["Wl"]):
        c = W @ x
        hid, gate, proj = c[:H], c[H:2 * H], c[2 * H:]
        g = np.where(hid >= 0, hid + 0.5, 1.0 / (1.0 + np.exp(-hid)))
        z = 1.0 / (1.0 + np.exp(-gate))
        h[i] = h[i] + z * (g - h[i])
        pg = 1.0 / (1.0 + np.exp(-proj))
        x = pg * h[i] + (1.0 - pg) * x
    return (p["Wd"] @ x)[:4], h


def man_obs_acro(g, up, acc, rpm, trim, a_prev, sp, thr, n_obs):
    """ts_manual.cuh man_obs (MAN_NOGPS, MAN_GYRO) for an acro command (man_command: om = (r, -p, -y) deg/s)."""
    o = list(np.clip(g / 5.0, -5, 5)) + list(up) + list(np.clip(acc / 9.81, -4, 4))
    o += [(rpm[0] - trim[0]) / 1e4, (rpm[1] - trim[1]) / 1e4] + list(a_prev)
    o += [sp[0] * D2R / 5.0, -sp[1] * D2R / 5.0, -sp[2] * D2R / 5.0, 0.0, 0.0, 0.0, (thr - 0.5) * 2.0, 1.0, 0.0, 0.0, 0.0]
    return np.array(o + [0.0] * (n_obs - len(o)))


def man_input(a, thr, dfn):
    """ts_manual.cuh man_input: elevons about the trim, the motors the throttle stick +- the difference."""
    u = np.zeros(4)
    for s in range(2):
        u[s] = np.clip(dfn["trim"][s] + a[s] * dfn["RNN_MAN_EL"], -dfn["RNN_EMAX"], dfn["RNN_EMAX"])
    pmin = dfn["RNN_PWM_MIN"]
    c = pmin + thr * (1.0 - pmin)
    d = 0.5 * (a[2] - a[3]) * dfn["RNN_MAN_DIFF"]
    r, l = c + d, c - d
    hi, lo = max(r, l), min(r, l)
    if hi > 1.0:
        r -= hi - 1.0
        l -= hi - 1.0
    elif lo < pmin:
        r += pmin - lo
        l += pmin - lo
    u[2], u[3] = np.clip(r, pmin, 1.0), np.clip(l, pmin, 1.0)
    return u


def smooth(rng, n, dim, tau, scale):
    """A first-order filtered noise path, n steps of 4 ms."""
    k = 1.0 - np.exp(-0.004 / tau)
    out, v = np.zeros((n, dim)), np.zeros(dim)
    for i in range(n):
        v += k * (rng.normal(0.0, scale * np.sqrt(2.0 / k), dim) - v)
        out[i] = v
    return out


def trim_u(src_main):
    txt = open(os.path.join(src_main, "flight/rnn_policy_data.c")).read()
    m = re.search(r"rnn_trim_u\[4\] = \{\s*([^}]*)\}", txt)
    return np.array([float(v.strip().rstrip("f")) for v in m.group(1).split(",")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("src_main", help="a src/main with flight/rnn_policy.{c,h} and the joint's rnn_policy_data.{h,c}")
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--bc-cols", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-src", help="a src/main with the gate racer's (non-joint) data: the gate part's parity")
    a = ap.parse_args()
    dfn = defines(a.src_main)
    dfn["trim"] = trim_u(a.src_main)
    n_obs, n_man = int(dfn["RNN_OBS"]), int(dfn["RNN_MAN_OBS"])
    trim = (dfn["RNN_RPM_TRIM_R"], dfn["RNN_RPM_TRIM_L"])
    pol = load_policy(a.policy, n_obs, a.bc_cols, a.hidden)
    lib = build(a.src_main, "joint")
    rng = np.random.default_rng(a.seed)
    N = a.steps

    # --- acro
    g = smooth(rng, N, 3, 0.15, 2.0)
    up = smooth(rng, N, 3, 0.5, 1.0) + np.array([1.0, 0.0, 0.0])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    acc = 9.81 * up + smooth(rng, N, 3, 0.1, 3.0)
    sp = np.clip(smooth(rng, N, 3, 0.4, 250.0), -400, 400)
    thr = np.clip(0.55 + smooth(rng, N, 1, 1.0, 0.25)[:, 0], 0.0, 1.0)
    rpm = 25000.0 + smooth(rng, N, 2, 0.3, 4000.0)
    lib.rnnPolicySetTask(1)
    lib.rnnPolicyReset(fptr(np.zeros(3)))
    h = np.zeros((2, a.hidden))
    x = np.zeros(19, np.float32)
    do, du, da = [], [], []
    for k in range(N):
        x[15], x[16] = 1.0, 2.0       # (the estimator's rpm: the acro observation must not read it)
        lib.rnnPolicySetManual(fptr(g[k]), fptr(up[k]), fptr(acc[k]), fptr(rpm[k]), fptr(sp[k]), ctypes.c_float(thr[k]))
        uf = np.zeros(4, np.float32)
        lib.rnnPolicyStep(fptr(x), uf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        of = np.ctypeslib.as_array(lib.rnnPolicyObs(), shape=(n_obs,)).copy()
        # the formula on the port's own previous action (its int8 network's), the float network on it
        a_prev = of[11:15].astype(float)
        o = man_obs_acro(g[k], up[k], acc[k], rpm[k], trim, a_prev, sp[k], thr[k], n_obs)
        mean, h = mingru_mean(pol, h, o)
        act = np.clip(mean, -1.0, 1.0)
        ub = man_input(act, thr[k], dfn)
        do.append(np.abs(of - o).max())
        du.append(np.abs(uf - ub))
        da.append(np.abs(act).mean())
    do, du = np.array(do), np.array(du)
    print(f"acro, {N} steps: |obs| max diff {do.max():.2e}; the port (int8) vs the float network on its observation: |du| elevon max {du[:, :2].max():.3f} deg mean "
          f"{du[:, :2].mean():.3f}, PWM max {du[:, 2:].max():.4f} mean {du[:, 2:].mean():.4f} "
          f"(mean |action| {np.mean(da):.2f})")

    # --- the waypoints: the manual part
    lib.rnnPolicySetTask(0)
    lib.rnnPolicyReset(fptr(np.zeros(3)))
    X = np.zeros((200, 19), np.float32)
    X[:, 6] = 1.0
    X[:, 0] = np.linspace(0.0, 10.0, 200)
    X[:, 1] = 5.0
    X[:, 3] = 3.0
    X[:, 15:17] = 25000.0
    O = []
    for k in range(len(X)):
        uf = np.zeros(4, np.float32)
        lib.rnnPolicyStep(fptr(X[k]), uf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        O.append(np.ctypeslib.as_array(lib.rnnPolicyObs(), shape=(n_obs,)).copy())
    O = np.array(O)
    hot = np.zeros(4)
    hot[3] = 1.0
    print(f"waypoints: manual part |nonzero| {np.abs(O[:, :n_man - 4]).max():.1e}, one-hot "
          f"{'ok' if np.allclose(O[:, n_man - 4:n_man], hot) else 'WRONG'}; gate part |max| {np.abs(O[:, n_man:]).max():.2f}")
    if a.ref_src:
        ref = build(a.ref_src, "ref")
        n_ref = int(defines(a.ref_src)["RNN_OBS"])
        ref.rnnPolicyReset(fptr(np.zeros(3)))
        R = []
        for k in range(len(X)):
            uf = np.zeros(4, np.float32)
            ref.rnnPolicyStep(fptr(X[k]), uf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            R.append(np.ctypeslib.as_array(ref.rnnPolicyObs(), shape=(n_ref,)).copy())
        R = np.array(R)
        # (the previous actions differ: each port's own network)
        cols = [c for c in range(n_ref) if not (35 <= c < 39)]
        print(f"waypoints: gate part vs the gate racer's port (but the previous actions): |diff| max "
              f"{np.abs(O[:, n_man:][:, cols] - R[:, cols]).max():.2e}")


if __name__ == "__main__":
    main()
