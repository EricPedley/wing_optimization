"""The native INDI attitude law for Betaflight's angle modes (the reference for
flight/indi.c's attitude mode), in Betaflight's frames:

  body B: x nose, y left, z top;  earth E: z up;  gyro = body rates, deg/s.

Hover angle (TAILSITTER ANGLE) levels the hover frame F = (x_h = belly,
y_h = left, z_h = nose); forward angle (ANGLE) levels the body frame.  The
command keeps F's heading and tilts it by the sticks, as Betaflight's level
loop reads them (angle_limit * rate / max rate), the tilt capped at the limit:

  R_Fc = Rz(psi) Ry(theta_c) Rx(phi_c),   R_c = R_Fc M^T  (M: F axes in body)
  zeta = log(R^T R_c)                     (body, deg)
  nu   = K_om (min(K_xi / K_om zeta, rate cap) + Omega_ref - gyro)
       = K_xi zeta + K_om (Omega_ref - gyro) below the cap  (deg/s^2, to the INDI core)

Omega_ref: hover -- the roll stick's rate about the nose (the hover's yaw);
forward -- the yaw stick's rate about body z.  K_xi / K_om scheduled hover ->
fast on Betaflight's speed estimate, as the tracker's (sim/flat_indi/controller.py).
Hover sticks as TAILSITTER ANGLE: pitch -> belly/back tilt, yaw -> sideways
tilt (Betaflight hands pidLevel -yaw), roll -> spin rate.
"""

import numpy as np

from sim.flat_indi.controller import qrot_np
from sim.mpc.plant import IQ
from sim.wing_tune import actual_rate

MAXR = 400.0
EW = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])     # BF earth axes (z up) in world (y up)
AERO_TO_B = np.diag([1.0, -1.0, -1.0])                                   # aero body (x, right, down) -> B
M_HOVER = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # columns: x_h, y_h, z_h in B


def R_bf(x):
    """Body B -> earth E rotation from the plant state."""
    return EW.T @ qrot_np(x[IQ]) @ AERO_TO_B


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def logm(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 0.5 * w if a < 1e-6 else a / (2 * np.sin(a)) * w


def stick_rate(s):
    return np.sign(s) * actual_rate(abs(s))


class AttitudeLaw:
    def __init__(self, mode, limit=45.0, k_hover=(60.0, 12.0), k_fast=(150.0, 25.0), v_sched=(2.0, 6.0),
                 rate_max=250.0, fwd_pitch_max=0.0):
        self.mode, self.limit, self.rate_max = mode, limit, rate_max
        self.fwd_pitch_max = fwd_pitch_max
        self.psi = None
        self.k_hover, self.k_fast, self.v_sched = np.asarray(k_hover), np.asarray(k_fast), v_sched
        self.M = M_HOVER if mode == "hover" else np.eye(3)

    def targets(self, sticks):
        """(phi_c, theta_c, Omega_ref) from sticks (roll, pitch, yaw in [-1, 1])."""
        r, p, y = sticks
        L = self.limit
        theta = L * stick_rate(p) / MAXR
        if self.mode == "hover":
            phi = L * (-stick_rate(y)) / MAXR
            om_ref = np.array([stick_rate(r), 0.0, 0.0])       # spin about the nose
        else:
            phi = L * stick_rate(r) / MAXR
            om_ref = np.array([0.0, 0.0, stick_rate(y)])       # yaw about body z
        if self.mode == "forward" and self.fwd_pitch_max > 0:
            pm = min(self.fwd_pitch_max, L)
            theta = float(np.clip(theta, -pm, pm))
        tilt = np.hypot(phi, theta)
        if tilt > L:
            phi, theta = phi * L / tilt, theta * L / tilt
        return np.radians(phi), np.radians(theta), om_ref

    def R_cmd(self, R, sticks):
        RF = R @ self.M
        if self.psi is None or abs(RF[2, 0]) < 0.95:          # held where F's x is near vertical
            self.psi = np.arctan2(RF[1, 0], RF[0, 0])
        psi = self.psi
        phi, theta, om_ref = self.targets(sticks)
        return Rz(psi) @ Ry(theta) @ Rx(phi) @ self.M.T, om_ref

    def nu(self, R, gyro, sticks, U):
        Rc, om_ref = self.R_cmd(R, sticks)
        zeta = np.degrees(logm(R.T @ Rc))
        lo, hi = self.v_sched
        xs = np.clip((U - lo) / (hi - lo), 0.0, 1.0)
        k_xi, k_om = self.k_hover + (self.k_fast - self.k_hover) * xs
        w = k_xi / max(k_om, 0.1) * zeta                       # the attitude loop's rate command, capped
        n = np.linalg.norm(w)
        if n > self.rate_max:
            w *= self.rate_max / n
        return k_om * (w + om_ref - gyro)


def frame_angles(R, mode):
    """Betaflight's (roll, pitch), deg: imu.c's, or the hover frame's (pid.c)."""
    u = R[2, :]                        # earth up in body axes (rMat row 2)
    if mode == "forward":
        return np.degrees(np.arctan2(u[1], u[2])), np.degrees(0.5 * np.pi - np.arccos(np.clip(-u[0], -1, 1)))
    ux, uy, uz = -u[2], u[1], u[0]
    return np.degrees(np.arctan2(uy, uz)), np.degrees(0.5 * np.pi - np.arccos(np.clip(-ux, -1, 1)))
