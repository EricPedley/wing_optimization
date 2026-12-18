"""Level-flight trim of a fitted model (sim.sysid.fit) at given airspeeds: the angle of attack and
symmetric elevon where lift balances weight and the pitching moment is zero, thrust balancing drag.

    uv run python -m sim.sysid.trim FIT.npz [--v 9,11,13]
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import fsolve

from sim.sysid import fit as F


def trim(m, P_theta, V, rpm_guess=22000.0):
    th = jnp.asarray(P_theta)

    def res(z):
        al, de, rpm = z[0], z[1], z[2] * 1e4
        d = one_state(m, V, al, de, rpm)
        f, wd, aux = m.predict(th, jnp.zeros(6), d)
        F_ = aux["F"][0]
        M_ = aux["M"][0]
        # level: body z force = -m g cos(al) along body z..., x: thrust - drag = m g sin(al) (flight path level)
        g = 9.81 * m.mass
        return np.array([float(F_[2] + g * np.cos(al)), float(M_[1]) * 100, float(F_[0] - g * np.sin(al))])

    def one_state(m, V, al, de, rpm):
        n = 260
        q = np.array([np.cos(-al / 2), 0, 0, np.sin(-al / 2)])  # unused: R built directly
        R = np.eye(3)
        va = np.array([V * np.cos(al), 0, V * np.sin(al)])
        d = dict(vel=jnp.tile(jnp.asarray(va, jnp.float32), (n, 1)),
                 gyro=jnp.zeros((n, 3)), elev_cmd=jnp.full((n, 2), de, jnp.float32),
                 rpm=jnp.full((n, 2), rpm, jnp.float32), rpm_dot=jnp.zeros((n, 2)),
                 knot_pos=jnp.zeros(n), R=jnp.tile(jnp.asarray(R, jnp.float32), (n, 1, 1)))
        return d

    z = fsolve(res, [0.08, 5.0, rpm_guess / 1e4], full_output=True)
    al, de, rpm = z[0][0], z[0][1], z[0][2] * 1e4
    return np.degrees(al), de, rpm, z[2] == 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fit", nargs="?")
    ap.add_argument("--v", default="9,11,13")
    a = ap.parse_args()
    m = F.Model()
    th = np.load(a.fit)["x"][:len(F.NAMES)] if a.fit else F.Model.prior()[0]
    P = F.Model.unpack(jnp.asarray(th))
    for V in map(float, a.v.split(",")):
        al, de, rpm, ok = trim(m, th, V)
        # the elevon the FC commands (servo-centre reading): the deflection less the neutral offset
        print(f"V {V:4.1f}: alpha {al:5.1f} deg, elevon command {de:5.1f} deg "
              f"(deflection {de + float(P['elev_sym0']):5.1f}), rpm {rpm:6.0f}  {'ok' if ok else 'NOT CONVERGED'}")
