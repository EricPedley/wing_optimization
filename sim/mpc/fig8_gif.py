"""3D GIF of the tailsitter's mesh flying the figure-eight under TinyMPC
(sim/mpc/fig8.py's PosTinyMPC, 10 ADMM iterations), with the reference drawn.

    uv run python -m sim.mpc.fig8_gif [--period 5] [--laps 1] [--out fig8_3d.gif]

Mesh: the wing's meshDir (sim/wing_mesh.py output, CAD frame: x fwd, y left,
z up, origin root LE, right half only), mirrored for the left half and placed
in the plant's aero body frame as the front end does (sim/frontend/wingmesh.h):
aero = (cgX + x, -y, cgZ - z).  Each elevon turns about its hinge by the
plant's servo state (+deg = TE down, right-hand about an axis pointing right).
Props are discs at the plant's motor arms.  World (y up) is drawn z-up.
"""

import argparse
import json
import os

import numpy as np

from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import G, IP, IQ, IR, IS, IV, IW, Plant, qrot


def read_stl(path):
    b = open(path, "rb").read()
    n = np.frombuffer(b, np.uint32, 1, 80)[0]
    a = np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    return a["v"].astype(float)


def rodrigues(axis, ang):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class Airframe:
    def __init__(self, wing_json, P):
        d = json.load(open(wing_json))
        mdir = os.path.join(os.path.dirname(wing_json), d["meshDir"])
        cgX, cgZ = d["cgX"], d.get("cgZ", 0.0)
        to_aero = lambda v, s: np.stack([cgX + v[..., 0], -s * v[..., 1], cgZ - v[..., 2]], -1)
        body, elev = read_stl(os.path.join(mdir, "body_right.stl")), read_stl(os.path.join(mdir, "elevon_right.stl"))
        # left half: mirror (and flip winding so normals stay outward)
        self.body = np.concatenate([to_aero(body, 1), to_aero(body, -1)[:, ::-1]])
        h = d["hinge"]
        v3 = lambda p: np.array([p["x"], p["y"], p["z"]])
        # servo state order {left, right}
        self.elev = [(to_aero(elev, -1)[:, ::-1], v3(h["pointL"]), v3(h["axisL"])),
                     (to_aero(elev, 1), v3(h["pointR"]), v3(h["axisR"]))]
        # prop discs at the motor arms, normal along body x
        r = 0.5 * d["propDiameter"]
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.stack([0 * th, r * np.cos(th), r * np.sin(th)], -1)
        self.props = [np.asarray(a) + ring for a in np.asarray(P.arm)]

    def triangles(self, x):
        """World-frame triangles of the body and the elevons, and prop discs."""
        R, p = np.asarray(qrot(x[IQ])), np.asarray(x[IP])
        tris = [self.body]
        for (v, hp, ax), deg in zip(self.elev, x[IS]):
            Rh = rodrigues(ax, np.radians(deg))
            tris.append((v - hp) @ Rh.T + hp)
        tris = np.concatenate(tris) @ R.T + p
        props = [pr @ R.T + p for pr in self.props]
        return tris, len(self.body), props

    def thrust(self, P, x):
        """Per-motor thrust (N, {right, left}), motor positions and the thrust axis, world."""
        R, p = np.asarray(qrot(x[IQ])), np.asarray(x[IP])
        arm = np.asarray(P.arm)
        vax = (R.T @ np.asarray(x[IV]))[0] + np.cross(np.asarray(x[IW]), arm)[:, 0]
        T = np.asarray(P.prop(np.asarray(x[IR]), vax)[0])
        return T, arm @ R.T + p, R[:, 0]


def w2p(a):
    """World (x, y up, z) -> plot (x, -z, y): right-handed, z up."""
    a = np.asarray(a)
    return np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=float, default=5.0)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default="fig8_tailsitter_3d.gif")
    a = ap.parse_args()

    P = Plant(F.WING)
    xs, us, _, _ = L.hover_trim(P)
    ref = lambda t: F.figure8(t, a.period)
    ctrl = F.PosTinyMPC(P, xs, us, ref)
    r = F.fly(P, xs, ctrl, a.period, a.laps)
    F.summary("TinyMPC", a.period, r, ctrl)
    T, X = r["T"], r["X"]
    af = Airframe(F.WING, P)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    rr = w2p(np.array([ref(t) for t in np.linspace(0, a.period, 400)]))
    path = w2p(X[:, IP])
    step = max(1, round(1.0 / (a.fps * F.DT)))
    frames = list(range(0, len(T), step))
    t_hover = 0.5 * P.mass * G
    k_arrow = 0.25 / t_hover                      # m per N: hover thrust draws 0.25 m
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)

    fig = plt.figure(figsize=(11, 5.2), dpi=90)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    axc = fig.add_subplot(1, 2, 2, projection="3d")
    CH = 0.22                                     # close-up half-width, m

    def vehicle(ax, x, k_arr):
        """The mesh, prop discs and thrust arrows (arrow length k_arr m per N)."""
        tris, nb, props = af.triangles(x)
        tris = w2p(tris); props = [w2p(pr) for pr in props]
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(nrm @ light)
        base = np.where(np.arange(len(tris))[:, None] < nb, [0.85, 0.85, 0.88], [0.95, 0.55, 0.15])
        ax.add_collection3d(Poly3DCollection(tris, facecolors=base * shade[:, None], edgecolors="none"))
        ax.add_collection3d(Poly3DCollection(props, facecolors=(0.2, 0.4, 0.9, 0.35), edgecolors="none"))
        Tm, mpos, nose = af.thrust(P, x)
        for Ti, mp, col in zip(Tm, mpos, ("tab:green", "tab:purple")):
            ax.quiver(*w2p(mp), *(w2p(nose) * k_arr * max(Ti, 0.0)), color=col, lw=2.0,
                      arrow_length_ratio=0.2)
        return Tm

    def draw(k):
        x = X[k]
        tk = max(T[k], 0)
        az = -60
        # overview, true scale
        ax.cla()
        Tm = vehicle(ax, x, k_arrow)
        ax.plot(rr[:, 0], rr[:, 1], rr[:, 2], "k:", lw=1.5, label="reference")
        ax.plot(*path[:k + 1].T, "r-", lw=1.2, label="TinyMPC")
        ax.scatter(*w2p(ref(tk)), color="k", s=12)
        ax.plot(rr[:, 0], rr[:, 1], 0 * rr[:, 2] - 0.6, color="0.75", lw=0.8)       # floor shadows
        ax.plot(path[:k + 1, 0], path[:k + 1, 1], 0 * path[:k + 1, 2] - 0.6, color="salmon", lw=0.8)
        ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_zlim(-0.6, 0.6)
        ax.set_box_aspect((2.8, 2.8, 1.2))
        ax.set_xlabel("span-wise x [m]"); ax.set_ylabel("belly-wise z [m]"); ax.set_zlabel("up [m]")
        ax.view_init(elev=28, azim=az)
        ax.legend(loc="upper left", fontsize=8)
        err = np.linalg.norm(X[k, IP] - ref(tk))
        ax.set_title(f"t = {T[k]:4.2f} s   tracking error {100 * err:3.0f} cm", fontsize=9)
        # chase close-up: same scale on all axes, centred on the vehicle
        axc.cla()
        c = w2p(x[IP])
        vehicle(axc, x, 0.5 * CH / t_hover)
        lo = max(k - round(0.6 / F.DT), 0)
        clip = lambda q: np.where(np.all(np.abs(q - c) < CH, axis=1, keepdims=True), q, np.nan)
        axc.plot(*clip(path[lo:k + 1]).T, "r-", lw=1.2)
        seg = w2p(np.array([ref(t) for t in np.linspace(max(tk - 0.6, 0), tk + 0.3, 200)]))
        axc.plot(*clip(seg).T, "k:", lw=1.5)
        axc.scatter(*w2p(ref(tk)), color="k", s=12)
        axc.set_xlim(c[0] - CH, c[0] + CH); axc.set_ylim(c[1] - CH, c[1] + CH); axc.set_zlim(c[2] - CH, c[2] + CH)
        axc.set_box_aspect((1, 1, 1))
        axc.set_xticklabels([]); axc.set_yticklabels([]); axc.set_zticklabels([])
        axc.view_init(elev=20, azim=az)
        axc.set_title(f"close-up   thrust R {Tm[0]:.2f} N (green)  L {Tm[1]:.2f} N (purple)\n"
                      f"hover {t_hover:.2f} N each   elevon L {x[IS][0]:+5.1f}  R {x[IS][1]:+5.1f} deg",
                      fontsize=9)
        fig.suptitle(f"Tailsitter figure-eight with TinyMPC (period {a.period:g} s); "
                     f"arrows: motor thrust", fontsize=11)

    anim = FuncAnimation(fig, draw, frames=frames)
    anim.save(a.out, writer=PillowWriter(fps=a.fps))
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
