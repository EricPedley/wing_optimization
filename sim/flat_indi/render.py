"""Animation of FlatINDI flying the planned oblong figure-eight (sim/flat_indi/plan.py):
a chase camera on the wing's mesh (elevons by the servo state, thrust arrows)
and a top-down overview of the reference and the flown track.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.render [--out flatindi_oblong.gif] [--fps 15]
"""

import argparse

import numpy as np

from sim.flat_indi import plan as PL
from sim.flat_indi.controller import FlatINDI, qrot_np
from sim.flat_indi.oblong import fly, with_heading
from sim.flat_indi.phi_model import fit
from sim.minsnap import MinSnap
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.fig8_gif import Airframe, w2p
from sim.mpc.plant import G, IP, IQ, IS, IV, Plant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="flatindi_oblong.gif")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--speedup", type=float, default=1.0, help="playback speed vs real time")
    ap.add_argument("--chase", type=float, default=6.0, help="chase view half-width, m")
    ap.add_argument("--mesh-scale", type=float, default=4.0, help="airframe drawn this much larger in the chase view")
    a = ap.parse_args()

    P = Plant(F.WING)
    xs0, us, _, _ = L.hover_trim(P)
    model = fit(P, speed=(0.0, 12.0), alpha_deg=(-10.0, 100.0), envelope=(2.0, 6.0, 8.0), aero_moment=True)
    traj = PL.make_traj()
    xs = with_heading(xs0, traj.psi(0.0))
    traj.fit_time(PL.make_feasible(FlatINDI(P, xs, us, traj, model=model, heading="ref"), PL.thrust_max_table(P)))
    xs = with_heading(xs0, traj.psi(0.0))
    ctrl = FlatINDI(P, xs, us, traj, model=model, heading="ref", f_lpf=40.0, servo_lead=0.5,
                    k_att_fast=(150.0,) * 3, k_rate_fast=(25.0,) * 3)
    r = fly(P, xs, ctrl, traj, traj.period + 1.0)
    T, X, e = r["T"], r["X"], r["e"]
    print(f"flown {T[-1]:.1f} s, crashed {r['crashed']}, err rms {np.sqrt(np.mean(e ** 2)):.2f} max {e.max():.2f} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    af = Airframe(F.WING, P)
    rr = np.array([traj(t)[0] for t in np.linspace(0, traj.period, 1500)])
    path = X[:, IP]
    step = max(1, round(a.speedup / (a.fps * F.DT)))
    frames = list(range(0, len(T), step))
    t_hover = 0.5 * P.mass * G
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    CH, MS = a.chase, a.mesh_scale
    # chase azimuth: behind the velocity, smoothed (and held at low speed)
    vp = w2p(X[:, IV])
    head = np.degrees(np.unwrap(np.arctan2(vp[:, 1], vp[:, 0])))
    az = np.empty(len(T)); az[0] = head[0] + 180 - 35
    for k in range(1, len(T)):
        tgt = head[k] + 180 - 35 if np.hypot(vp[k, 0], vp[k, 1]) > 1.5 else az[k - 1]
        az[k] = az[k - 1] + (tgt - az[k - 1]) * min(1.0, F.DT / 0.6)

    fig = plt.figure(figsize=(12, 5.6), dpi=80)
    axc = fig.add_subplot(1, 2, 1, projection="3d")
    axo = fig.add_subplot(1, 2, 2)

    def vehicle(ax, x, k_arr, scale=1.0):
        c0 = w2p(x[IP])
        tris, nb, props = af.triangles(x)
        tris = c0 + (w2p(tris) - c0) * scale
        props = [c0 + (w2p(pr) - c0) * scale for pr in props]
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(nrm @ light)
        base = np.where(np.arange(len(tris))[:, None] < nb, [0.85, 0.85, 0.88], [0.95, 0.55, 0.15])
        ax.add_collection3d(Poly3DCollection(tris, facecolors=base * shade[:, None], edgecolors="none"))
        ax.add_collection3d(Poly3DCollection(props, facecolors=(0.2, 0.4, 0.9, 0.35), edgecolors="none"))
        Tm, mpos, nose = af.thrust(P, x)
        for Ti, mp, col in zip(Tm, mpos, ("tab:green", "tab:purple")):
            ax.quiver(*(c0 + (w2p(mp) - c0) * scale), *(w2p(nose) * k_arr * scale * max(Ti, 0.0)), color=col,
                      lw=2.0, arrow_length_ratio=0.2)
        return Tm

    rp = w2p(rr)

    def draw(k):
        x = X[k]
        t = T[k]
        c = w2p(x[IP])
        R = qrot_np(x[IQ])
        nose = np.degrees(np.arcsin(np.clip(R[1, 0], -1, 1)))
        speed = np.linalg.norm(x[IV])
        # chase camera
        axc.cla()
        Tm = vehicle(axc, x, 0.12 / t_hover, MS)
        clip = lambda q: np.where(np.all(np.abs(q - c) < CH, axis=1, keepdims=True), q, np.nan)
        trail = w2p(path[:k + 1])
        # the whole reference and track inside the window, and their shadows on
        # a ground plane below (the depth cue the gridless view needs)
        gz = c[2] - 0.7 * CH
        shadow = lambda q: np.c_[q[:, :2], np.full(len(q), gz)]
        axc.plot(*clip(shadow(rp)).T, color="0.8", lw=1.0)
        axc.plot(*clip(shadow(trail)).T, color="#f3b6b6", lw=1.0)
        axc.plot(*clip(rp).T, "k:", lw=1.5)
        axc.plot(*clip(trail).T, "r-", lw=1.6)
        axc.plot([c[0], c[0]], [c[1], c[1]], [gz, c[2]], color="0.7", lw=0.6)
        axc.scatter(*w2p(traj(t)[0]), color="k", s=12)
        axc.set_xlim(c[0] - CH, c[0] + CH); axc.set_ylim(c[1] - CH, c[1] + CH); axc.set_zlim(c[2] - CH, c[2] + CH)
        axc.set_box_aspect((1, 1, 1))
        axc.set_axis_off()
        axc.view_init(elev=35, azim=az[k])
        axc.set_title(f"chase view (airframe drawn {MS:g}x)   thrust R {Tm[0]:.2f} N (green)  L {Tm[1]:.2f} N (purple)   hover {t_hover:.2f} N\n"
                      f"elevon L {x[IS][0]:+5.1f}  R {x[IS][1]:+5.1f} deg", fontsize=9)
        # top-down overview (world x right, world z down the page)
        axo.cla()
        axo.plot(rr[:, 0], rr[:, 2], "k:", lw=1.5, label="min-snap reference")
        axo.plot(path[:k + 1, 0], path[:k + 1, 2], "r-", lw=1.3, label="FlatINDI")
        axo.plot(*traj(t)[0][[0, 2]], "ko", ms=4)
        axo.plot(x[IP][0], x[IP][2], "o", color="tab:red", ms=6)
        hx = R[[0, 2], 0]                              # nose, projected
        if np.linalg.norm(hx) > 0.05:
            axo.annotate("", xy=(x[IP][0] + 3 * hx[0], x[IP][2] + 3 * hx[1]), xytext=(x[IP][0], x[IP][2]),
                         arrowprops=dict(arrowstyle="->", color="tab:red"))
        axo.plot(*np.array(PL.WAYPOINTS)[:, [0, 2]].T, "s", color="0.6", ms=4, label="waypoints")
        axo.set_aspect("equal"); axo.set_xlim(-6, 54); axo.set_ylim(14, -14)
        axo.set_xlabel("x [m]"); axo.set_ylabel("z [m]"); axo.grid(alpha=0.3)
        axo.legend(loc="lower right", fontsize=8)
        axo.set_title(f"t = {t:5.2f} s   speed {speed:4.1f} m/s   nose {nose:+5.1f} deg above horizon\n"
                      f"tracking error {100 * e[k]:3.0f} cm", fontsize=9)
        fig.suptitle("FlatINDI (flatness + INDI, Tal & Karaman) on a min-snap hover -> forward flight -> hover lap, "
                     "pod_abs_trim", fontsize=11)

    anim = FuncAnimation(fig, draw, frames=frames)
    anim.save(a.out, writer=PillowWriter(fps=a.fps))
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
