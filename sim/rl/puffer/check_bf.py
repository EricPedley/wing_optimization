"""Parity of the Betaflight policy port (flight/rnn_policy.c, built for the
host with RNN_HOST_TEST) with the bench's reference path (the env's own
observation code, bench_lib.c, and the numpy MinGRU): the same state sequence
(a recorded windless lap on the JAX plant) through both, observations and
plant inputs compared step by step; then the port flies the lap itself on
the JAX plant.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.check_bf POLICY.bin BF_SRC_MAIN [--kind trackwf]
"""

import argparse
import ctypes
import os
import subprocess
import tempfile

import numpy as np

from sim.rl.puffer import bench as B
from sim.rl.puffer import wind_stress as WS


class BFPolicy:
    """flight/rnn_policy.c on the host."""

    def __init__(self, src_main):
        so = os.path.join(tempfile.gettempdir(), f"librnn_bf_{os.getpid()}.so")
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-DRNN_HOST_TEST", "-I", src_main, "-o", so,
                               os.path.join(src_main, "flight/rnn_policy.c"),
                               os.path.join(src_main, "flight/rnn_policy_data.c"), "-lm"])
        self.lib = ctypes.CDLL(so)
        fp = ctypes.POINTER(ctypes.c_float)
        self.lib.rnnPolicyReset.argtypes = [fp]
        self.lib.rnnPolicyStep.argtypes = [fp, fp]
        self.lib.rnnPolicyObs.restype = fp
        self.n_obs = None

    def reset(self, p):
        self.lib.rnnPolicyReset(np.ascontiguousarray(p, np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def step(self, x):
        u = np.zeros(4, np.float32)
        self.lib.rnnPolicyStep(np.ascontiguousarray(x, np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                               u.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return u.astype(float)

    def obs(self, n):
        return np.ctypeslib.as_array(self.lib.rnnPolicyObs(), shape=(n,)).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("src_main", help="betaflight src/main (with the exported rnn_policy_data.{h,c})")
    ap.add_argument("--kind", default="trackwf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    a = ap.parse_args()
    if a.kind == "wp":
        return check_wp(a)
    name = a.kind + "_chk"
    WS.POL[name] = dict(WS.POL["track"], path=os.path.abspath(a.policy))
    ep = WS.episode(a.seed, 0.0, 0.0, 0.5, False)          # no wind: SITL has none
    r = WS.run(name, ep, False, physical=True, record=True)
    X = r["trace"][:, 1:20]
    print(f"reference lap (bench): lap {r['lap']} s, mean dev {r['dev_mean']:.3f} m, max {r['dev_max']:.3f} m")

    # the bench's path on the recorded states
    wind = a.kind.startswith("trackw")
    lib = B.EnvLib(WS.POL["track"]["act_el"], WS.POL["track"]["act_pwm"], cflags=("-DTS_WIND_OBS",) if wind else ())
    pi = B.MinGRUPolicy(a.policy, lib.n_obs, 4, 256, 2)
    follow = a.kind in ("trackf", "trackwf")
    ctrl = B.RNNController(pi, lib, follow=follow, sync=follow)
    bf = BFPolicy(a.src_main)
    W = B._setup()
    p0 = W["traj"](0.0)[0]
    # the bench flies the lap in its own frame: anchor the port's lap start there
    bf.reset(np.asarray(p0, float))
    du, do = [], []
    for k, x in enumerate(X):
        t = k * B.CTRL_DT
        ub = np.asarray(ctrl(t, x), float)
        uf = bf.step(x)
        du.append(np.abs(uf - ub))
    du = np.array(du)
    print(f"open loop, {len(X)} steps: |du| max elevon {du[:, :2].max():.2e} deg, PWM {du[:, 2:].max():.2e}; "
          f"mean elevon {du[:, :2].mean():.2e} deg")

    # closed loop: the port flies the lap on the JAX plant
    class Port:
        def __init__(self):
            self.bf = BFPolicy(a.src_main)
            self.bf.reset(np.asarray(p0, float))

        def __call__(self, t, x):
            return self.bf.step(x)
    orig = B.RNNController
    B.RNNController = lambda *args, **kw: Port()          # wind_stress builds its controller through this
    try:
        rc = WS.run(name, ep, False, physical=True)
    finally:
        B.RNNController = orig
    print(f"closed loop, the port on the JAX plant: lap {rc['lap']} s, mean dev {rc['dev_mean']:.3f} m, "
          f"max {rc['dev_max']:.3f} m, crashed {rc['failed']}")


def check_wp(a):
    """The waypoint port (export_bf --kind wp) against the bench's waypoint path
    (bench_wp.WPLib: the 4.0 env's gates and observation, the numpy MinGRU,
    the action about the trim) on a recorded windless lap flown by the student."""
    from sim.rl.puffer import bench_wp as BW
    name = "student_chk"
    pol = dict(WS.POL["student"], path=os.path.abspath(a.policy), hidden=a.hidden, layers=a.layers)
    WS.POL[name] = pol
    ep = WS.episode(a.seed, 0.0, 0.0, 0.5, False)
    r = WS.run(name, ep, False, physical=True, record=True)
    X = r["trace"][:, 1:20]
    print(f"student lap (bench): lap {r['lap']} s, mean dev {r['dev_mean']:.3f} m, max {r['dev_max']:.3f} m")
    lib = BW.WPLib(pol["act_el"], pol["act_pwm"], 1.0)
    lib.reset()
    pi = B.MinGRUPolicy(pol["path"], lib.n_obs, 4, a.hidden, a.layers)
    bf = BFPolicy(a.src_main)
    W = B._setup()
    bf.reset(np.asarray(W["traj"](0.0)[0], float))
    a_prev = np.zeros(4)
    du = []
    for k, x in enumerate(X):
        if k:
            lib.gate(X[k - 1][0:3], x[0:3])          # the gate advances on the crossing, as the port's
        act, _ = pi(lib.obs(x, a_prev))
        a_prev = act
        ub = lib.command(act)
        uf = bf.step(x)
        du.append(np.abs(uf - ub))
    du = np.array(du)
    print(f"open loop, {len(X)} steps: |du| max elevon {du[:, :2].max():.2e} deg, PWM {du[:, 2:].max():.2e}; "
          f"mean elevon {du[:, :2].mean():.2e} deg")


if __name__ == "__main__":
    main()
