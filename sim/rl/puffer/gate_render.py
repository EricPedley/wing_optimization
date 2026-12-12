"""Pictures of a rollout saved by gate_eval.py on a course file (one env of it):

    # an animated 3D GIF (matplotlib): gates, the trail coloured by speed, the airframe's axes
    PYTHONPATH=. uv run python -m sim.rl.puffer.gate_render gif ROLL.npz COURSE.dat OUT.gif [--env 0] [--mission 4]

    # flight.json for the three.js replay page (the "First autonomous lap" artifact's format:
    # the CAD model over the park imagery; the page loads flight.json, model.json, sat.jpg, bbox.json)
    PYTHONPATH=. uv run python -m sim.rl.puffer.gate_render replay ROLL.npz COURSE.dat flight.json [--env 0] [--mission 4]

--mission K: the course's first K points are the mission's waypoints (a course file may hold
several laps of it); the replay's origin is waypoint 0, as the artifact's map (bbox.json) is.
Frames: the sim world is x west, y up, z north, body x nose, y right wing, z belly (plant.h); the
replay scene is x east, y up, z south and its mesh (pod_abs_trim CAD) has x nose, y left wing,
z top -- checked against the real log, whose model points nose-up at engagement.
"""

import argparse
import json

import numpy as np

from sim.rl.puffer.gate_analysis import qrot

DT = 0.004


def course_points(path, course=0):
    from sim.rl.puffer.sitl_flight import records
    R = records(path)
    return R[f"c{course}_wp"].reshape(-1, 3)


def gif(roll, course, out, env=0, mission=4, fps=20, trail_s=10.0, size_x=5.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    z = np.load(roll)
    X, O = z["X"][:, env], z["O"][:, env]
    W = course_points(course)
    T = len(X)
    P = np.c_[-X[:, 0], X[:, 2], X[:, 1]]                 # east, north, up
    Wg = np.c_[-W[:, 0], W[:, 2], W[:, 1]]
    spd = np.linalg.norm(X[:, 3:6], axis=1)
    toE = lambda v: np.array([-v[0], v[2], v[1]])
    gates = []
    for i in range(mission):                              # 4 m frames square to the chord of the neighbours
        d = Wg[(i + 1) % mission] - Wg[(i - 1) % mission]
        d /= np.linalg.norm(d)
        s = np.cross(d, [0, 0, 1.0]); s /= np.linalg.norm(s)
        u = np.cross(s, d)
        c, h = Wg[i], 2.0
        gates.append(np.array([c + h * (s + u), c + h * (s - u), c + h * (-s - u), c + h * (-s + u), c + h * (s + u)]))
    every = max(1, int(round(1 / (fps * DT))))            # real time
    frames = range(every, T, every)
    fig = plt.figure(figsize=(10, 7.5), dpi=90)
    ax = fig.add_subplot(111, projection="3d")
    lo, hi = np.minimum(P.min(0), Wg.min(0)) - 5, np.maximum(P.max(0), Wg.max(0)) + 5
    zlo = min(lo[2], -1)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(zlo, hi[2] + 5)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], (hi[2] + 5 - zlo) * 1.5))
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.set_zlabel("up (m)")
    ax.view_init(elev=28, azim=-60)
    for g in gates:
        ax.plot(g[:, 0], g[:, 1], g[:, 2], color="0.25", lw=2)
    for i in range(mission):
        ax.text(Wg[i, 0], Wg[i, 1], Wg[i, 2] + 3.0, f"wp{i}", fontsize=10, color="0.2", weight="bold")
    trail = Line3DCollection([np.stack([P[0], P[1]])], cmap="plasma", lw=2)
    trail.set_clim(0, max(10.0, float(spd.max())))
    ax.add_collection3d(trail)
    body = [ax.plot([], [], [], color=c, lw=l)[0] for c, l in (("k", 3), ("tab:blue", 3), ("tab:red", 2))]
    shadow, = ax.plot([], [], [], color="0.6", lw=1)
    txt = fig.text(0.04, 0.92, "", fontsize=12, family="monospace")
    fig.text(0.04, 0.96, f"{roll} env {env}, real time; airframe drawn {2 * size_x / 0.31:.0f}x: black nose, blue wings, red belly", fontsize=9)
    fig.colorbar(trail, ax=ax, shrink=0.5, pad=0.08).set_label("speed (m/s)")

    def draw(k):
        a = max(0, k - int(trail_s / DT))
        if k - a > 2:
            trail.set_segments(np.stack([P[a:k][:-1], P[a:k][1:]], 1))
            trail.set_array(spd[a:k][:-1])
        R = qrot(X[k, 6:10])
        c = P[k]
        nose, wing, belly = toE(R[:, 0]), toE(R[:, 1]), toE(R[:, 2])
        for line, (p0, p1) in zip(body, ((c - size_x * 0.4 * nose, c + size_x * nose), (c - size_x * wing, c + size_x * wing),
                                          (c, c + size_x * 0.5 * belly))):
            line.set_data_3d([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]])
        shadow.set_data_3d(P[a:k, 0], P[a:k, 1], np.full(k - a, zlo))
        pitch = np.degrees(np.arcsin(np.clip(R[1, 0], -1, 1)))
        txt.set_text(f"t {k * DT:5.1f} s   speed {spd[k]:5.1f} m/s   height {c[2]:5.1f} m   nose {pitch:+4.0f} deg   "
                     f"gates {int((O[:k + 1, 2] > 0).sum())}")

    FuncAnimation(fig, draw, frames=frames).save(out, writer=PillowWriter(fps=fps))
    print("wrote", out, len(frames), "frames")


def quat_xyzw(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    else:
        s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    w, x, y, z = q
    return [round(float(v), 4) for v in (x, y, z, w)]


def replay(roll, course, out, env=0, mission=4, every=10):
    z = np.load(roll)
    X = z["X"][:, env]
    W = course_points(course)
    idx = np.arange(0, len(X), every)
    C = np.diag([-1.0, 1.0, -1.0])                        # sim world -> the scene
    Rx = np.diag([1.0, -1.0, -1.0])                       # sim body -> the mesh
    E0, N0 = -W[0, 0], W[0, 2]                            # waypoint 0: the page's origin
    q, beta, nose = [], [], []
    for k in idx:
        R = qrot(X[k, 6:10])
        q.append(quat_xyzw(C @ R @ Rx))
        v = X[k, 3:6]
        s = np.linalg.norm(v)
        vb = R.T @ v
        beta.append(round(float(np.degrees(np.arcsin(np.clip(vb[1] / s, -1, 1)))), 1) if s > 2 else 0.0)
        nose.append(round(float(np.degrees(np.arcsin(np.clip(R[1, 0], -1, 1)))), 1))
    g = X[idx, 19].astype(int)
    el, pwm = X[idx, 13:15], X[idx, 17:19]               # elevons L, R (deg); PWM R, L
    F = dict(t0=0.0, dt=DT * every, n=int(len(idx)),
             N=[round(float(v), 2) for v in X[idx, 2] - N0], E=[round(float(v), 2) for v in -X[idx, 0] - E0],
             H=[round(float(v), 2) for v in X[idx, 1]], q=q,
             gate=[int((v - 1) % mission + 1) for v in g],
             spd=[round(float(v), 2) for v in np.linalg.norm(X[idx, 3:6], axis=1)],
             s2=[int(np.clip(1500 - v / 0.09, 1000, 2000)) for v in el[:, 0]],   # the firmware's servo map
             s3=[int(np.clip(1500 + v / 0.09, 1000, 2000)) for v in el[:, 1]],
             m0=[int(48 + 1999 * v) for v in pwm[:, 1]], m1=[int(48 + 1999 * v) for v in pwm[:, 0]],
             beta=beta, nose=nose,
             wps=[[round(float(W[i, 2] - N0), 2), round(float(-W[i, 0] - E0), 2), round(float(W[i, 1]), 2),
                   round(float(W[i, 1]), 3)] for i in range(mission)],
             gps=[], home=0.0, ground=0.0)
    json.dump(F, open(out, "w"), separators=(",", ":"))
    print(f"wrote {out}: {len(idx)} samples, {F['dt']:.3f} s apart")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("gif", "replay"))
    ap.add_argument("rollout")
    ap.add_argument("course", help="the course file the rollout flew (its course 0)")
    ap.add_argument("out")
    ap.add_argument("--env", type=int, default=0)
    ap.add_argument("--mission", type=int, default=4, help="the mission's waypoint count (the course's first points)")
    a = ap.parse_args()
    (gif if a.what == "gif" else replay)(a.rollout, a.course, a.out, env=a.env, mission=a.mission)


if __name__ == "__main__":
    main()
