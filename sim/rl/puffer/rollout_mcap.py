"""Foxglove recordings (MCAP) of gate-racer rollouts: the offline evaluation's episodes (gate_eval.py)
and SITL flights (sitl_flight.py's SITL_FLIGHT_NPZ).

    # the bad episodes of an offline rollout, one .mcap each (crashes, then the worst holds / sinks);
    # save the rollout with gate_eval --save-obs to get the policy's inputs as well
    PYTHONPATH=. uv run --with foxglove-sdk python -m sim.rl.puffer.rollout_mcap eval ROLL.npz \\
        --courses COURSES.dat --out DIR [--env E ...] [--worst 3]

    # a SITL flight (the firmware's policy; no inputs, but the FC's INS error and policy state)
    PYTHONPATH=. uv run --with foxglove-sdk python -m sim.rl.puffer.rollout_mcap sitl FLIGHT.npz OUT.mcap

Topics: /tf (world -> body), /scene (the wing on body; gates, the finish in orange, the flown path,
the ground), /target (the next gate: a sphere and a line from the wing), /state (position, height,
speed, nose pitch, Euler angles, body rates, gate, distance to the next gate and to the finish,
...), /policy/action and /policy/obs (named; eval only), /fc (SITL only), /events (gate crossings
with their miss, the finish, crashes).  The world is ENU (x east, y north, z up), origin as the
sim's (x west, y up, z north); the body FLU.  Episodes after a crash's reset are cut off.
"""

import argparse
import os

import numpy as np

from sim.bbl2mcap import P as SITL_BODY, rot_to_quat, scene_for
from sim.rl.puffer.gate_analysis import courses, qrot
from sim.rl.puffer.sitl_flight import normals

DT = 0.004
FW = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])       # sim world (x west, y up, z north) -> ENU
FRD = np.diag([1.0, -1.0, -1.0])                               # plant body (x nose, y right, z belly) <- FLU
T0 = 1_765_670_400 * 10**9                                     # a nominal wall clock for the log (2025-12-14)

ACT = ["el0", "el1", "pwm0", "pwm1"]


def obs_names(n):
    """ts_wp.h wp_obs (WP_NOSPEED) [+ wind] [+ WP_FINE] [+ TS_GATE_MODE] names."""
    names = []
    for k in range(3):
        names += [f"gate{k}_pos_{a}" for a in "xyz"] + [f"gate{k}_nrm_{a}" for a in "xyz"]
    names += [f"vel_body_{a}" for a in "xyz"] + [f"up_in_body_{a}" for a in "xyz"]
    names += [f"R{r}{c}" for r in (0, 2) for c in range(3)]
    names += [f"rate_{a}" for a in "xyz"] + ["rpm0", "rpm1"] + [f"prev_{a}" for a in ACT]
    extra = [f"wind_body_{a}" for a in "xyz"] + [f"gate0_fine_{a}" for a in "xyz"] + ["mode_race", "mode_hold"]
    names += extra[: max(0, n - len(names))]
    names += [f"obs{i}" for i in range(len(names), n)]
    return names[:n]


def stamp(M, ns):
    return M.Timestamp(sec=ns // 10**9, nsec=ns % 10**9)


def pose(M, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)):
    return M.Pose(position=M.Vector3(x=float(p[0]), y=float(p[1]), z=float(p[2])),
                  orientation=M.Quaternion(w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3])))


def line(M, pts, rgba, width=2.0, strip=True):
    return M.LinePrimitive(
        type=M.LinePrimitiveLineType.LineStrip if strip else M.LinePrimitiveLineType.LineList,
        thickness=width, scale_invariant=True, pose=pose(M),
        points=[M.Point3(x=float(x), y=float(y), z=float(z)) for x, y, z in pts],
        color=M.Color(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3]))


def gate_entities(M, W, finish=True, half=2.0):
    """4 m frames square to ts_wp.h's gate normals, labels; W in the sim world."""
    N = normals(W) @ FW.T
    Wg = W @ FW.T
    lines, texts = [], []
    for i, (c, d) in enumerate(zip(Wg, N)):
        if i == len(Wg) - 1 and np.linalg.norm(c - Wg[0]) < 0.1 and not finish:
            continue
        s = np.cross(d, [0, 0, 1.0])
        s = s / np.linalg.norm(s) if np.linalg.norm(s) > 1e-6 else np.array([1.0, 0, 0])
        u = np.cross(s, d)
        sq = [c + half * (s + u), c + half * (s - u), c + half * (-s - u), c + half * (-s + u), c + half * (s + u)]
        last = i == len(Wg) - 1
        lines.append(line(M, sq, (1.0, 0.55, 0.1, 1.0) if last else (0.85, 0.85, 0.9, 0.9), 3.0 if last else 2.0))
        texts.append(M.TextPrimitive(pose=pose(M, c + [0, 0, half + 0.6]), billboard=True, font_size=14.0,
                                     scale_invariant=True, color=M.Color(r=1.0, g=1.0, b=1.0, a=0.9),
                                     text=f"finish (wp{i})" if last else f"wp{i}"))
    return M.SceneEntity(frame_id="world", id="gates", lines=lines, texts=texts)


def ground_entity(M, center, z, size=200.0):
    return M.SceneEntity(frame_id="world", id="ground", cubes=[M.CubePrimitive(
        pose=pose(M, (center[0], center[1], z - 0.05)), size=M.Vector3(x=size, y=size, z=0.1),
        color=M.Color(r=0.35, g=0.45, b=0.3, a=0.5))])


class Writer:
    def __init__(self, out):
        import foxglove
        from foxglove import messages as M
        from foxglove.channels import FrameTransformsChannel, LogChannel, SceneUpdateChannel
        self.fg, self.M = foxglove, M
        self.ctx = foxglove.Context()
        self.w = foxglove.open_mcap(out, allow_overwrite=True, context=self.ctx)
        self.tf = FrameTransformsChannel("/tf", context=self.ctx)
        self.scene = SceneUpdateChannel("/scene", context=self.ctx)
        self.target = SceneUpdateChannel("/target", context=self.ctx)
        self.log = LogChannel("/events", context=self.ctx)
        self.json = {}

    def ns(self, t):
        return T0 + int(round(t * 1e9))

    def body(self, t, p, q):
        M = self.M
        self.tf.log(M.FrameTransforms(transforms=[M.FrameTransform(
            timestamp=stamp(M, self.ns(t)), parent_frame_id="world", child_frame_id="body",
            translation=M.Vector3(x=float(p[0]), y=float(p[1]), z=float(p[2])),
            rotation=M.Quaternion(w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3])))]),
            log_time=self.ns(t))

    def topic(self, name, t, msg):
        import json
        if name not in self.json:
            props = {k: ({"type": "array", "items": {"type": "number"}} if isinstance(v, list) else
                         {"type": "number"} if isinstance(v, (int, float)) else {"type": "string"})
                     for k, v in msg.items()}
            schema = self.fg.Schema(name=name.strip("/").replace("/", "."), encoding="jsonschema",
                                    data=json.dumps({"type": "object", "properties": props}).encode())
            self.json[name] = self.fg.Channel(name, schema=schema, message_encoding="json", context=self.ctx)
        self.json[name].log(msg, log_time=self.ns(t))

    def event(self, t, text, level="Info"):
        M = self.M
        self.log.log(M.Log(timestamp=stamp(M, self.ns(t)), level=getattr(M.LogLevel, level), message=text,
                           name="rollout"), log_time=self.ns(t))

    def static(self, t, ents):
        self.scene.log(self.M.SceneUpdate(entities=ents), log_time=self.ns(t))

    def aim(self, t, p, g):
        M = self.M
        self.target.log(M.SceneUpdate(entities=[M.SceneEntity(
            frame_id="world", id="target",
            spheres=[M.SpherePrimitive(pose=pose(M, g), size=M.Vector3(x=0.6, y=0.6, z=0.6),
                                       color=M.Color(r=1.0, g=0.2, b=0.6, a=0.8))],
            lines=[line(M, [p, g], (1.0, 0.2, 0.6, 0.6), 1.5)])]), log_time=self.ns(t))

    def close(self):
        self.w.close()


def euler_nose(Rfg):
    roll = np.degrees(np.arctan2(Rfg[:, 2, 1], Rfg[:, 2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-Rfg[:, 2, 0], -1, 1)))
    yaw = np.degrees(np.arctan2(Rfg[:, 1, 0], Rfg[:, 0, 0]))
    nose_up = np.degrees(np.arcsin(np.clip(Rfg[:, 2, 0], -1, 1)))
    return np.stack([roll, -pitch, yaw], 1), nose_up


def episode_end(O, e):
    """(steps of the first episode, crashed): the done step's state is already the next episode's (the
    env resets inside its step), so the episode is the steps before it."""
    d = np.where(O[:, e, 0] > 0)[0]
    return (int(d[0]), bool(O[d[0], e, 1] > 0)) if len(d) else (O.shape[0], False)


def write_eval(z, WS, e, out, ground, every=2):
    X, A, O = z["X"], z["A"], z["O"]
    S = z.get("S")
    k1, crashed = episode_end(O, e)
    x = X[:k1, e].astype(float)
    c = int(x[0, 22])
    W = WS[c] if c in WS else None
    t = np.arange(k1) * DT
    R = qrot(x[:, 6:10])
    Rfg = FW @ R @ FRD
    q = rot_to_quat(Rfg)
    p = x[:, 0:3] @ FW.T
    v = x[:, 3:6] @ FW.T
    eul, nose = euler_nose(Rfg)
    g = x[:, 19].astype(int)
    wr = Writer(out)
    M = wr.M
    ents = [scene_for("body", (0.95, 0.95, 0.95, 1.0), M),
            M.SceneEntity(frame_id="world", id="path", lines=[line(M, p[::5], (0.2, 0.6, 1.0, 0.8))]),
            ground_entity(M, p[0], -ground)]
    if W is not None:
        ents.append(gate_entities(M, W))
        F = W[-1] @ FW.T
    wr.static(0.0, ents)
    names = obs_names(S.shape[2]) if S is not None else None
    fin_seen = False
    for k in range(0, k1, every):
        wr.body(t[k], p[k], q[k])
        m = dict(t=float(t[k]), pos=p[k].tolist(), height=float(p[k, 2] + ground), speed=float(np.linalg.norm(v[k])),
                 vel=v[k].tolist(), vz=float(v[k, 2]), nose_up_deg=float(nose[k]), euler_deg=eul[k].tolist(),
                 rates_deg=np.degrees(x[k, 10:13]).tolist(), elevon=x[k, 13:15].tolist(), rpm=x[k, 15:17].tolist(),
                 pwm=x[k, 17:19].tolist(), gate=int(g[k]), course=c)
        if W is not None and g[k] < len(W):
            G = W[g[k]] @ FW.T
            m.update(dist_gate=float(np.linalg.norm(G - p[k])), dist_finish=float(np.linalg.norm(F - p[k])),
                     horiz_finish=float(np.linalg.norm((F - p[k])[:2])), below_finish=float(F[2] - p[k, 2]))
            if k % 10 == 0:
                wr.aim(t[k], p[k], G)
        wr.topic("/state", t[k], m)
        wr.topic("/policy/action", t[k], {n: float(a) for n, a in zip(ACT, A[k, e])})
        if S is not None:
            wr.topic("/policy/obs", t[k], {n: float(o) for n, o in zip(names, S[k, e])})
    for k in np.where(O[:k1, e, 2] > 0)[0]:
        gi = int(X[k - 1, e, 19]) if k else 0
        last = W is not None and gi == len(W) - 1
        wr.event(t[k], f"{'FINISH' if last and not fin_seen else 'gate'} wp{gi} crossed, miss {O[k, e, 3]:.2f} m, "
                       f"speed {np.linalg.norm(v[k]):.1f} m/s")
        fin_seen |= last
    if crashed:
        # ts_core.h's terminations: the ground, |body rate| > 30 rad/s, non-finite state, the position
        # error (off with gate_eval --max-pos-err 1000); the terminating state itself is the reset's
        h = p[k1 - 1, 2] + ground
        why = "ground" if h < 0.2 else f"body rate > 30 rad/s (tumble limit; {np.linalg.norm(x[k1 - 1, 10:13]):.0f} rad/s a step before)"
        wr.event(t[k1 - 1], f"CRASH ({why}) at height {h:.1f} m, speed {np.linalg.norm(v[k1 - 1]):.1f} m/s, "
                            f"nose {nose[k1 - 1]:.0f} deg, gate {g[k1 - 1]}", "Error")
    wr.close()
    return t[k1 - 1], crashed


def pick_bad(z, WS, worst=3):
    """(env, reason) of the crashes, the worst holds (distance from the finish from 6 s after it) and
    the deepest sinks (height below the course's lowest waypoint) of an offline rollout."""
    X, O = z["X"], z["O"]
    picks, hold, sink = [], [], []
    for e in range(X.shape[1]):
        k1, crashed = episode_end(O, e)
        x = X[:k1, e]
        c = int(x[0, 22])
        W = WS.get(c)
        if crashed:
            picks.append((e, f"crash_{k1 * DT:.0f}s_gate{int(x[-1, 19])}"))
            continue
        if W is None:
            continue
        sink.append((float(W[:, 1].min() - x[:, 1].min()), e))
        gl = len(W) - 1
        f = np.where((O[:k1, e, 2] > 0) & (x[:, 19] == gl))[0]
        if len(f) and k1 - f[0] > 3000:
            hold.append((float(np.linalg.norm(x[f[0] + 1500:, 0:3] - W[gl], axis=1).max()), e))
    for d, e in sorted(hold, reverse=True)[:worst]:
        picks.append((e, f"hold_max{d:.1f}m"))
    for d, e in sorted(sink, reverse=True)[:worst]:
        if all(e != p for p, _ in picks):
            picks.append((e, f"sink{d:.1f}m"))
    return picks


def write_sitl(f, out):
    x = dict(np.load(f))
    W = x["W"]
    t = x["ts"] - x["ts"][0]
    on = x["dbg4"].astype(int) % 10 == 1
    R = np.stack([np.stack([x[f"r{a}{b}"] for b in range(3)], -1) for a in range(3)], -2)
    Rfg = FW @ R @ SITL_BODY
    q = rot_to_quat(Rfg)
    p = np.c_[x["posx"], x["posy"], x["posz"]] @ FW.T
    v = np.c_[x["vx"], x["vy"], x["vz"]] @ FW.T
    eul, nose = euler_nose(Rfg)
    g = x["dbg5"].astype(int)
    F = W[-1] @ FW.T
    wr = Writer(out)
    M = wr.M
    wr.static(0.0, [scene_for("body", (0.95, 0.95, 0.95, 1.0), M), gate_entities(M, W), ground_entity(M, p[0], 0.0),
                    M.SceneEntity(frame_id="world", id="path", lines=[line(M, p[on], (0.2, 0.6, 1.0, 0.8))])])
    last_g, k_on = -1, None
    for k in range(len(t)):
        wr.body(t[k], p[k], q[k])
        m = dict(t=float(t[k]), engaged=int(on[k]), pos=p[k].tolist(), height=float(p[k, 2]),
                 speed=float(np.linalg.norm(v[k])), vel=v[k].tolist(), vz=float(v[k, 2]), nose_up_deg=float(nose[k]),
                 euler_deg=eul[k].tolist(), wind=(np.c_[x["windx"], x["windy"], x["windz"]][k] @ FW.T).tolist(),
                 gate=int(g[k]), dist_finish=float(np.linalg.norm(F - p[k])), horiz_finish=float(np.linalg.norm((F - p[k])[:2])),
                 below_finish=float(F[2] - p[k, 2]))
        if on[k] and 0 <= g[k] < len(W):
            G = W[g[k]] @ FW.T
            m["dist_gate"] = float(np.linalg.norm(G - p[k]))
            if k % 3 == 0:
                wr.aim(t[k], p[k], G)
        wr.topic("/state", t[k], m)
        wr.topic("/fc", t[k], dict(motor=[float(x["m0"][k]), float(x["m1"][k])], servo=[float(x["sv0"][k]), float(x["sv1"][k])],
                                   elevon=[float(x["elevL"][k]), float(x["elevR"][k])], rpm=[float(x["rpm0"][k]), float(x["rpm1"][k])],
                                   rc=[float(x[f"rc{i}"][k]) for i in (0, 1, 2, 3, 6)],
                                   ins_err_m=[float(x[f"dbg{i}"][k]) / 100 for i in range(3)], heading_err_deg=float(x["dbg3"][k]) / 10,
                                   debug=[float(x[f"dbg{i}"][k]) for i in range(8)]))
        if on[k] and k_on is None:
            k_on = k
            wr.event(t[k], "policy engaged")
        if on[k] and g[k] != last_g and last_g >= 0:
            wr.event(t[k], f"{'FINISH targeted' if g[k] == len(W) - 1 else 'next gate'} wp{g[k]} "
                           f"(height {p[k, 2]:.1f} m, speed {np.linalg.norm(v[k]):.1f} m/s)")
        if on[k]:
            last_g = g[k]
        if k_on is not None and not on[k] and on[k - 1]:
            wr.event(t[k], "policy disengaged", "Warning")
    wr.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("eval", "sitl"))
    ap.add_argument("rollout")
    ap.add_argument("out", nargs="?", help="sitl: the .mcap")
    ap.add_argument("--courses", help="eval: the course file the rollout flew (gate_eval's TAILSITTER_COURSES)")
    ap.add_argument("--outdir", "--out-dir", dest="outdir", help="eval: where the .mcap files go")
    ap.add_argument("--env", type=int, action="append", help="eval: these envs (else the bad ones)")
    ap.add_argument("--worst", type=int, default=3, help="eval: how many of the worst holds and sinks")
    ap.add_argument("--ground", type=float, default=10.0, help="eval: gate_eval's --ground (m below the origin)")
    a = ap.parse_args()
    if a.what == "sitl":
        write_sitl(a.rollout, a.out)
        print(f"wrote {a.out}")
        return
    z = dict(np.load(a.rollout))                      # once: an .npz decompresses on every access
    WS = courses(a.courses)
    os.makedirs(a.outdir, exist_ok=True)
    picks = [(e, "env") for e in a.env] if a.env else pick_bad(z, WS, a.worst)
    stem = os.path.splitext(os.path.basename(a.rollout))[0]
    for e, why in picks:
        out = os.path.join(a.outdir, f"{stem}_env{e:03d}_{why}.mcap")
        dur, crashed = write_eval(z, WS, e, out, a.ground)
        print(f"{os.path.basename(out)}: {dur:.1f} s{' (crash)' if crashed else ''}")


if __name__ == "__main__":
    main()
