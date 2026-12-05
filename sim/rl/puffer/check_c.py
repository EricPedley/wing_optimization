"""Hold the C plant (PufferLib ocean/tailsitter/plant.h) to the JAX plant:
aero force/moment at random states, and multi-step rollouts nominal and
perturbed.  Builds the ctypes library from check_lib.c.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.check_c
"""

import ctypes
import os
import subprocess
import tempfile

import jax.numpy as jnp
import numpy as np

from sim import wing_jax as wj
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import IQ, Plant, qmul
from sim.rl.env import Perturbed
from sim.rl.puffer.export import DEFAULT_OUT

SRC = os.path.join(os.path.dirname(DEFAULT_OUT), "check_lib.c")


def build():
    so = os.path.join(tempfile.gettempdir(), "libtscheck_%d.so" % os.getpid())
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, SRC, "-lm"])
    lib = ctypes.CDLL(so)
    lib.ts_c_load(DEFAULT_OUT.encode())
    return lib


def ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def c_aero(lib, vel, om, el, thr):
    F_, M_ = np.zeros(3), np.zeros(3)
    args = [np.ascontiguousarray(a, float) for a in (vel, om, el, thr)]
    lib.ts_c_aero(*map(ptr, args), ptr(F_), ptr(M_))
    return F_, M_


def prm_vec(d):
    return np.r_[d["mass"], d["inertia"], d["thrust"], d["servo_tau"], d["servo_rate"], d["kv"], d["motor_r"],
                 d["prop_inertia"], d["elevon"], d["bat_r"], d["vfull"], d["wind"], d["f_ext"], d["m_ext"]]


def main():
    lib = build()
    lib.ts_c_step.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2 + [ctypes.c_double, ctypes.c_int,
                                                                       ctypes.POINTER(ctypes.c_double)]
    P = Plant(F.WING)
    w, s = P.model.w, P.model.s
    rng = np.random.default_rng(0)
    errF, errM, scF, scM = [], [], [], []
    for k in range(300):
        V = rng.uniform(0, 16)
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        vel = V * d if k % 3 else np.array([V, 0.3 * rng.normal(), V * rng.uniform(-0.3, 1.5)])
        om = rng.normal(scale=2.0, size=3)
        el = rng.uniform(-45, 45, 2)
        thr = rng.uniform(-0.05, 0.5, 2)
        Fj, Mj = wj.forces_moments(w, s, jnp.asarray(vel), jnp.asarray(om), jnp.asarray(el), jnp.asarray(thr))
        Fc, Mc = c_aero(lib, vel, om, el, thr)
        errF.append(np.abs(Fc - np.asarray(Fj)).max()); errM.append(np.abs(Mc - np.asarray(Mj)).max())
        scF.append(np.abs(Fj).max()); scM.append(np.abs(Mj).max())
    errF, errM = np.array(errF), np.array(errM)
    print(f"aero, 300 states: |dF| max {errF.max():.2e} N (|F| median {np.median(scF):.2e}), "
          f"|dM| max {errM.max():.2e} N m (|M| median {np.median(scM):.2e})")
    i = int(np.argmax(errF / (np.array(scF) + 1e-3)))
    print(f"   worst relative F: {errF[i]:.2e} of {scF[i]:.2e}")

    xs, us, _, _ = L.hover_trim(P)
    xs = np.asarray(xs)
    nominal = dict(mass=1.0, inertia=np.ones(3), thrust=1.0, servo_tau=1.0, servo_rate=1.0, kv=1.0, motor_r=1.0,
                   prop_inertia=1.0, elevon=1.0, bat_r=1.0, vfull=P.vfull, wind=np.zeros(3), f_ext=np.zeros(3),
                   m_ext=np.zeros(3))
    pert = dict(mass=1.08, inertia=np.array([0.8, 1.2, 1.1]), thrust=0.96, servo_tau=1.4, servo_rate=0.8, kv=1.03,
                motor_r=1.15, prop_inertia=1.2, elevon=0.75, bat_r=1.4, vfull=3.9, wind=np.array([1.0, -0.5, 0.7]),
                f_ext=np.array([0.02, -0.01, 0.03]), m_ext=np.array([5e-4, -3e-4, 7e-4]))
    dt = 1.0 / 2000
    for name, d in (("nominal", nominal), ("perturbed", pert)):
        x0 = xs.copy()
        x0[3:6] = [4.0, 0.5, -1.0]
        x0[10:13] = [0.5, -0.3, 0.8]
        x0[IQ] = np.asarray(qmul(x0[IQ], np.array([np.cos(0.2), np.sin(0.2), 0.0, 0.0])))
        u = np.r_[np.asarray(us)[:2] + [8.0, -5.0], np.asarray(us)[2:] + [0.05, -0.03]]
        if name == "nominal":
            Pj = P
        else:
            prm = {k: jnp.asarray(v) for k, v in d.items() if k not in ("wind", "f_ext", "m_ext")}
            Pj = Perturbed(P, prm, (jnp.asarray(d["wind"]), jnp.asarray(d["f_ext"]), jnp.asarray(d["m_ext"])))
        xj = jnp.asarray(x0)
        for _ in range(200):
            xj = Pj._step_impl(xj, jnp.asarray(u), dt)
        xc = x0.copy()
        lib.ts_c_step(ptr(xc), ptr(np.ascontiguousarray(u)), dt, 200, ptr(np.ascontiguousarray(prm_vec(d))))
        xj = np.asarray(xj)
        print(f"{name}: 200 steps (0.1 s) |dx| p {np.abs(xc[0:3] - xj[0:3]).max():.2e} v {np.abs(xc[3:6] - xj[3:6]).max():.2e} "
              f"q {np.abs(xc[6:10] - xj[6:10]).max():.2e} om {np.abs(xc[10:13] - xj[10:13]).max():.2e} "
              f"servo {np.abs(xc[13:15] - xj[13:15]).max():.2e} rpm {np.abs(xc[15:17] - xj[15:17]).max():.2e} "
              f"(moved v by {np.abs(xj[3:6] - x0[3:6]).max():.2f}, om by {np.abs(xj[10:13] - x0[10:13]).max():.2f})")


if __name__ == "__main__":
    main()
