"""Reference trajectories for the controller comparisons (sim/flat_indi,
sim/mpc, sim/rl): ref(t) -> (p, v, a) in the sim's world frame (y up).

Oblong8: a figure-eight in the horizontal plane (world x, z) with one lobe
much longer than the other.  The long lobe is flown fast -- past the wing's
~9 m/s level-flight speed (pod_abs_trim), so tracking it means a transition
to forward flight, a wing-borne turn and a transition back -- and the short
one at hover speed, so the aircraft has to pull back into a hover for it.

It is built from curvature along the arc, so its accelerations are set
directly: the speed changes on the long lobe's straight legs (from the
crossing, at hover speed, to V_fwd and back, at about a_along), the turns
are arcs of radius R (turn acceleration V^2 / R) entered and left through
smooth curvature ramps, and each lobe is a half-lobe and its mirror image
about the x axis.  The crossing angle is solved so the long lobe closes;
the short lobe's straight legs so it closes at that angle.

    PYTHONPATH=. uv run python -m sim.trajectories      # its numbers
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq


def smoothstep5(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def half_lobe(gamma, D, R, ramp, ds):
    """From the crossing (origin) at heading gamma (from +x toward +z): a
    straight D, then a right turn (curvature ramped smoothly to 1/R over
    `ramp`) until the heading is -pi/2.  Points (n, 2) in (x, z)."""
    pts, h, sig = [np.zeros(2)], gamma, 0.0
    while h > -np.pi / 2:
        k = smoothstep5((sig - D) / ramp) / R if ramp > 0 else float(sig >= D) / R
        step = ds
        if h - k * ds < -np.pi / 2:              # the last step ends exactly at -pi/2
            step = (h + np.pi / 2) / k
        h -= k * step
        pts.append(pts[-1] + step * np.array([np.cos(h), np.sin(h)]))
        sig += step
    return np.array(pts)


@dataclass
class Oblong8:
    V_fwd: float = 11.0          # m/s on the long lobe's turn
    V_hover: float = 1.0         # m/s on the short lobe and at the crossing
    a_along: float = 3.0         # m/s^2, the transitions' peak along-path acceleration
    R_long: float = 12.0         # m: V_fwd^2 / R = 10 m/s^2 in the wing-borne turn
    ramp_long: float = 8.0
    R_short: float = 0.6         # m: V_hover^2 / R = 1.7 m/s^2
    ramp_short: float = 0.3
    center: tuple = (0.0, 0.0, 0.0)
    ds: float = 0.005
    n: int = 40000

    def __post_init__(self):
        dV2 = self.V_fwd ** 2 - self.V_hover ** 2
        # V^2 blended by a quintic smoothstep over s_acc: peak dV/dt = 1.875 dV2 / (2 s_acc)
        self.s_acc = 1.875 * dV2 / (2 * self.a_along)
        D = self.s_acc + 2.0
        z_tip = lambda g: half_lobe(g, D, self.R_long, self.ramp_long, self.ds)[-1, 1]
        self.gamma = brentq(z_tip, 1e-3, np.pi / 2 - 1e-3, xtol=1e-9)
        L = half_lobe(self.gamma, D, self.R_long, self.ramp_long, self.ds)
        zs = lambda Ds: half_lobe(self.gamma, Ds, self.R_short, self.ramp_short, self.ds)[-1, 1]
        self.D_short = brentq(zs, 0.0, 100.0, xtol=1e-8)
        S = half_lobe(self.gamma, self.D_short, self.R_short, self.ramp_short, self.ds)
        assert abs(L[-1, 1]) < 1e-4 and abs(S[-1, 1]) < 1e-4
        L[-1, 1] = S[-1, 1] = 0.0                          # the tips, on the axis
        # in path order from the short lobe's tip: its second half, the long
        # lobe out and back, the short lobe's first half
        Sx = S * [-1, 1]
        segs = [(Sx * [1, -1])[::-1], L[1:], (L * [1, -1])[::-1][1:], Sx[1:]]
        pts = np.concatenate(segs)
        kind = np.concatenate([np.zeros(len(segs[0])), np.ones(len(segs[1])), 2 * np.ones(len(segs[2])),
                               np.zeros(len(segs[3]))])
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        # arc length from the crossing along the long lobe (out) / to it (back)
        n0, n1 = len(segs[0]), len(segs[0]) + len(segs[1])
        n2 = n1 + len(segs[2])
        sig = np.zeros(len(pts))
        sig[n0:n1] = seg[n0:n1] - seg[n0 - 1]
        sig[n1:n2] = seg[n2 - 1] - seg[n1:n2]
        V2 = self.V_hover ** 2 + dV2 * smoothstep5(sig / self.s_acc) * (kind > 0)
        V = np.sqrt(V2)
        t = np.r_[0.0, np.cumsum(np.diff(seg) * 0.5 * (1 / V[1:] + 1 / V[:-1]))]
        self.period = float(t[-1])
        # positions as a cubic spline in arc length; v = p' V and a = p'' V^2 +
        # p' d(V^2)/ds / 2, analytic (differencing the polyline would put an
        # acceleration spike at every vertex)
        cs = CubicSpline(seg, pts)
        cv = CubicSpline(seg, V2)
        self.t = np.linspace(0.0, self.period, self.n)
        su = np.interp(self.t, t, seg)
        d1, d2 = cs(su, 1), cs(su, 2)
        Vu2 = cv(su)
        v2 = d1 * np.sqrt(Vu2)[:, None]
        a2 = d2 * Vu2[:, None] + d1 * 0.5 * cv(su, 1)[:, None]
        lift = lambda q: np.stack([q[:, 0], np.zeros(len(q)), q[:, 1]], 1)
        self.p = lift(cs(su)) + np.asarray(self.center)
        self.v, self.a = lift(v2), lift(a2)

    def __call__(self, t):
        t = float(t) % self.period
        return tuple(np.array([np.interp(t, self.t, X[:, i]) for i in range(3)]) for X in (self.p, self.v, self.a))

    def summary(self):
        sp = np.linalg.norm(self.v, axis=1)
        a = self.a
        at = np.einsum("ij,ij->i", a, self.v) / np.maximum(sp, 1e-9)
        an = np.sqrt(np.maximum(np.sum(a * a, 1) - at * at, 0.0))
        long = self.p[:, 0] > 0
        return (f"Oblong8: period {self.period:.1f} s, path {np.trapezoid(sp, self.t):.0f} m, crossing angle "
                f"{np.degrees(self.gamma):.1f} deg, short-lobe legs {self.D_short:.2f} m; x {self.p[:, 0].min():.1f}.."
                f"{self.p[:, 0].max():.1f} m, z {self.p[:, 2].min():.1f}..{self.p[:, 2].max():.1f} m\n"
                f"  speed {sp.min():.1f}..{sp.max():.1f} m/s; turn accel max {an[long].max():.1f} m/s^2 (long lobe), "
                f"{an[~long].max():.1f} (short); along-path accel {at.min():.1f}..{at.max():.1f} m/s^2; "
                f"time on the long lobe {np.mean(long) * self.period:.1f} s of {self.period:.1f}")


if __name__ == "__main__":
    print(Oblong8().summary())
