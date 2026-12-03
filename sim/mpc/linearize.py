"""Trim and linearize the tailsitter plant (sim/mpc/plant.py) for TinyMPC.

Error state (15), about a trim (x*, u*):
  dv (3) world velocity, phi (3) attitude error in the body frame
  (q = q* (x) [1, phi/2]), dom (3) body rate, dservo (2), drpm (2), dpwmf (2)
Position is dropped: nothing the attitude/rate loops care about depends on it.
"""

import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import expm
from scipy.optimize import least_squares

from sim.mpc.plant import G, NX, NU, IV, IQ, IW, IS, IR, IF, qmul, qrot

NE = 15
EV, EPHI, EW, ES, ER, EF = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 11),
                            slice(11, 13), slice(13, 15))
# the controller's sub-models: indices into the 15-state error
RATE = np.r_[6:15]                  # om, servo, rpm, pwmf
ATT = np.r_[3:15]                   # phi + RATE
FULL = np.r_[0:15]                  # v + ATT


def nose_up(theta=0.0):
    """Body->world quaternion: nose up (+y world), belly toward +z world,
    pitched back by theta about the body y axis (nose toward -x... per sign)."""
    R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c, s = np.cos(theta), np.sin(theta)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    from sim.mpc.plant import rot2q
    return rot2q(R0 @ Ry)


def retract(xs, d):
    """Full state from an error state about xs."""
    phi = d[EPHI]
    dq = jnp.concatenate([jnp.ones(1), 0.5 * phi])
    q = qmul(xs[IQ], dq)
    q = q / jnp.linalg.norm(q)
    x = xs.at[IV].add(d[EV]).at[IQ].set(q).at[IW].add(d[EW])
    return x.at[IS].add(d[ES]).at[IR].add(d[ER]).at[IF].add(d[EF])


def local(xs, x):
    """Error state of x about xs (inverse of retract to first order)."""
    qs, q = xs[IQ], x[IQ]
    qi = qs * jnp.array([1.0, -1.0, -1.0, -1.0])
    dq = qmul(qi, q)
    dq = dq * jnp.sign(dq[0] + 1e-12)
    phi = 2.0 * dq[1:]
    return jnp.concatenate([x[IV] - xs[IV], phi, x[IW] - xs[IW], x[IS] - xs[IS],
                            x[IR] - xs[IR], x[IF] - xs[IF]])


def hover_trim(P, pwm0=None):
    """Hover at zero velocity: pitch tilt, symmetric elevon, PWM (both
    sides) and rpm such that the airframe is unaccelerated."""

    def full(z):
        th, de, pwm, rpm = z
        x = jnp.zeros(NX)
        x = x.at[IQ].set(jnp.asarray(nose_up(0.0)))
        c, s = jnp.cos(th / 2), jnp.sin(th / 2)
        x = x.at[IQ].set(qmul(x[IQ], jnp.stack([c, 0.0, s, 0.0])))
        x = x.at[IS].set(jnp.stack([de, de])).at[IR].set(jnp.stack([rpm, rpm]))
        x = x.at[IF].set(jnp.stack([pwm, pwm]))
        u = jnp.stack([de, de, pwm, pwm])
        return x, u

    sc = jnp.array([1.0, 1.0, 1.0, 1e4])          # rpm in units of 10^4

    def res(zs):
        x, u = full(zs * sc)
        xd = P.xdot(x, u)
        # horizontal in the tilt's plane (world z: the tilt is about body y,
        # which is world x here, so world x sees none of it), vertical,
        # pitch acceleration, rpm'
        return jnp.stack([xd[5], xd[4], xd[11], xd[15] / 1e4])

    J = jax.jit(jax.jacfwd(res))
    r = jax.jit(res)
    # start at the PWM and rpm that hold the weight statically: from far off
    # (a weaker powertrain) it can wander to a falling, flipped "solution"
    if pwm0 is None:
        W = P.mass * G / 2
        lo, hi = 0.05, 1.0
        for _ in range(40):
            pwm0 = 0.5 * (lo + hi)
            rl, rh = 0.0, float(P.vfull) * pwm0 * float(P.kv)
            for _ in range(60):
                rpm0 = 0.5 * (rl + rh)
                # the pack sags with the current this rpm draws
                v = float(P.vbat(jnp.array([pwm0, pwm0]), jnp.array([rpm0, rpm0]))) * pwm0
                if float(P.motor_torque(v, rpm0)) > float(P.prop(rpm0, 0.0)[1]):
                    rl = rpm0
                else:
                    rh = rpm0
            if float(P.prop(rpm0, 0.0)[0]) < W:
                lo = pwm0
            else:
                hi = pwm0
        z0 = [0.0, 0.0, pwm0, rpm0 / 1e4]
    else:
        z0 = [0.0, 0.0, pwm0, 2.5]
    sol = least_squares(lambda z: np.asarray(r(jnp.asarray(z))), z0,
                        jac=lambda z: np.asarray(J(jnp.asarray(z))), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    z = sol.x * np.asarray(sc)
    x, u = full(jnp.asarray(z))
    xd = np.asarray(P.xdot(x, u))
    return np.asarray(x), np.asarray(u), z, xd


# secant step per error-state coordinate and input: the size of excursion the
# loop is expected to see.  The aero model is not smooth at zero airspeed
# (hover), so its tangent there is no use; the secant over these is.
STEP_X = np.array([0.5, 0.5, 0.5,  0.05, 0.05, 0.05,  1.0, 1.0, 1.0,  3.0, 3.0,  500.0, 500.0,  0.02, 0.02])
STEP_U = np.array([3.0, 3.0, 0.03, 0.03])


def linearize_secant(P, xs, us, step_x=STEP_X, step_u=STEP_U):
    """Like `linearize`, by central differences of the error dynamics."""
    xs, us = jnp.asarray(xs), jnp.asarray(us)

    def fe(d, du):
        x = retract(xs, d)
        xd = P.xdot(x, us + du)
        qi = x[IQ] * jnp.array([1.0, -1.0, -1.0, -1.0])
        phid = 2.0 * qmul(qi, xd[IQ])[1:]
        return jnp.concatenate([xd[IV], phid, xd[IW], xd[IS], xd[IR], xd[IF]])

    D = np.concatenate([np.diag(step_x), np.zeros((NU, NE))])
    DU = np.concatenate([np.zeros((NE, NU)), np.diag(step_u)])
    f = jax.jit(jax.vmap(fe))
    fp = np.asarray(f(jnp.asarray(D), jnp.asarray(DU)))
    fm = np.asarray(f(jnp.asarray(-D), jnp.asarray(-DU)))
    h = np.concatenate([step_x, step_u])
    J = ((fp - fm) / (2 * h[:, None])).T
    f0 = np.asarray(fe(jnp.zeros(NE), jnp.zeros(NU)))
    return J[:, :NE], J[:, NE:], f0


def linearize(P, xs, us):
    """Continuous (A, B) of the error dynamics about (xs, us), and the
    residual drift f0 (zero at a true trim)."""
    xs, us = jnp.asarray(xs), jnp.asarray(us)

    def fe(d, du):
        x = retract(xs, d)
        xd = P.xdot(x, us + du)
        # error-state derivative: the same components; the attitude's through
        # phi' = 2 vec(q*^-1 (x) q'), exact at d = 0
        qi = x[IQ] * jnp.array([1.0, -1.0, -1.0, -1.0])
        phid = 2.0 * qmul(qi, xd[IQ])[1:]
        return jnp.concatenate([xd[IV], phid, xd[IW], xd[IS], xd[IR], xd[IF]])

    z, zu = jnp.zeros(NE), jnp.zeros(NU)
    A = np.asarray(jax.jacfwd(fe, 0)(z, zu))
    B = np.asarray(jax.jacfwd(fe, 1)(z, zu))
    f0 = np.asarray(fe(z, zu))
    return A, B, f0


def discretize(A, B, dt):
    """Zero-order hold."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]
