"""Blackbox (+ sim truth) to MCAP, for Foxglove.

    uv run --with foxglove-sdk python -m sim.bbl2mcap sim/logs/20261019_120000
    uv run --with foxglove-sdk python -m sim.bbl2mcap ~/Downloads/LOG00012.BFL

A sim flight folder (written by the front end, sim/frontend/flightlog.h)
holds fc.bbl, Betaflight's own blackbox, and truth.bin, the sim's ground
truth at every 1 ms physics step; both are on the FC clock, so they line up
exactly.  A bare .bbl/.BFL (e.g. from the real wing) converts on its own, one
MCAP per log in the file.  The front end runs this automatically on disarm
(--wait: until Betaflight has finished writing fc.bbl).

Topics
  /fc/blackbox   every blackbox frame: PID terms (axisP/I/D/F), setpoint,
                 rcCommand, gyroADC (deg/s, FLU: [0] roll right +, [1] = -q,
                 [2] = -r), motor, servo, imuQuaternion (w, x, y, z), flight
                 mode flags ...
  /fc/gps        blackbox GPS frames, if any
  /sim/truth     sim ground truth: position, attitude, body rates (pqr),
                 airspeed, alpha/beta, moments about the CG -- aero_m* (all
                 strip aerodynamics) = elevon_m* (the elevons' share) +
                 airframe_m* (the rest), prop_m* (thrust, reaction, gyro) --
                 elevons, thrust, stalled strips per side ...
  /tf            world -> body (truth) and world -> body_fc (the FC's own
                 attitude estimate, drawn at the true position)
  /scene         wing planform in body and body_fc; flight path in world

Frames: world is x = launch heading, y = left, z = up; body is x = nose,
y = left wing, z = dorsal (FLU), origin at the CG.  Moments in /sim/truth
are in the aero frame (x forward, y right, z down): mx > 0 rolls right
wing down, my > 0 pitches nose up, mz > 0 yaws nose right; p, q, r likewise.

Needs blackbox_decode (betaflight/blackbox-tools) on PATH, or in
~/.local/bin, for the blackbox; foxglove-sdk comes from `--with`.
"""

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS_BUILT = os.path.join(ROOT, "sim", "as_built.json")
TRUTH_HZ = 500          # /sim/truth rate (physics runs at 1 kHz)
TF_HZ = 100             # /tf rate

# sim body (x port, y dorsal, z nose) -> FLU body, and sim world (x launch
# heading, y up, z right) -> Foxglove world (x launch heading, y left, z up):
# v_simbody = P v_flu, v_fg = Q v_simworld
P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
Q = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def find_decoder():
    exe = shutil.which("blackbox_decode")
    if exe:
        return exe
    alt = os.path.expanduser("~/.local/bin/blackbox_decode")
    return alt if os.path.exists(alt) else None


def wait_stable(path, settle=2.0, timeout=120.0):
    """Betaflight keeps writing fc.bbl for a moment after disarm."""
    t0, last, since = time.time(), -1, time.time()
    while time.time() - t0 < timeout:
        size = os.path.getsize(path) if os.path.exists(path) else -1
        if size != last:
            last, since = size, time.time()
        elif size > 0 and time.time() - since >= settle:
            return True
        time.sleep(0.25)
    return os.path.exists(path)


# --- blackbox -----------------------------------------------------------------

def decode_bbl(path):
    """[(main_rows, gps_rows)] per log in the file; rows are dicts."""
    exe = find_decoder()
    if exe is None:
        print("blackbox_decode not found; skipping the blackbox", file=sys.stderr)
        return []
    work = tempfile.mkdtemp(prefix="bbl2mcap_")
    # rotation stays raw: Betaflight logs gyro/setpoint in deg/s already, and
    # the SITL's gyro_scale header would rescale them to nonsense
    subprocess.run([exe, "--unit-frame-time", "us",
                    "--unit-vbat", "V", "--unit-amperage", "A", "--output-dir", work,
                    path], capture_output=True, text=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    logs = []
    for main in sorted(glob.glob(os.path.join(work, f"{stem}.[0-9][0-9].csv"))):
        gps = main[:-4] + ".gps.csv"
        logs.append((read_csv(main), read_csv(gps) if os.path.exists(gps) else []))
    shutil.rmtree(work, ignore_errors=True)
    return logs


def clean_name(h):
    h = h.strip()
    return h.split(" (")[0] if " (" in h else h


def read_csv(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        hdr = [clean_name(h) for h in next(r)]
        rows = []
        for line in r:
            if len(line) != len(hdr):
                continue
            rows.append(dict(zip(hdr, (v.strip() for v in line))))
    return rows


def num(v):
    try:
        return float(v)
    except ValueError:
        return v


def group_frame(row):
    """{'axisP[0]': .., 'axisP[1]': ..} -> {'axisP': [.., ..]}; flags stay strings."""
    out, arrays = {}, {}
    for k, v in row.items():
        if k.endswith("]") and "[" in k:
            base, idx = k[:-1].split("[")
            arrays.setdefault(base, {})[int(idx)] = num(v)
        else:
            out[k] = num(v)
    for base, d in arrays.items():
        out[base] = [d[i] for i in sorted(d)]
    if "imuQuaternion" in out:      # x, y, z of a unit quaternion, w >= 0
        x, y, z = (c / 32767.0 for c in out["imuQuaternion"])
        out["imuQuaternion"] = [float(np.sqrt(max(0.0, 1 - x * x - y * y - z * z))), x, y, z]
    return out


# --- sim truth ------------------------------------------------------------------

def read_truth(path):
    with open(path, "rb") as f:
        meta = json.loads(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4")
    cols = meta["columns"]
    n = len(data) // len(cols)
    data = data[: n * len(cols)].reshape(n, len(cols)).astype(float)
    return meta, {c: data[:, i] for i, c in enumerate(cols)}


def rot_to_quat(R):
    """Unit quaternion (w, x, y, z) of each 3x3 rotation in R[n,3,3]."""
    w = np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2])) / 2
    x = np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2])) / 2
    z = np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2])) / 2
    x = np.copysign(x, R[:, 2, 1] - R[:, 1, 2])
    y = np.copysign(y, R[:, 0, 2] - R[:, 2, 0])
    z = np.copysign(z, R[:, 1, 0] - R[:, 0, 1])
    q = np.stack([w, x, y, z], 1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_rot(q):
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def derive_truth(c):
    R = np.stack([c[f"r{i}{j}"] for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3)
    Rfg = Q @ R @ P                                     # FLU body -> Foxglove world
    pos = np.stack([c["pos_x"], c["pos_y"], c["pos_z"]], 1) @ Q.T
    vel = np.stack([c["vel_x"], c["vel_y"], c["vel_z"]], 1) @ Q.T
    w_world = np.stack([c["omega_x"], c["omega_y"], c["omega_z"]], 1)
    wb = np.einsum("nji,nj->ni", R, w_world)            # sim body axes
    pqr = np.degrees(np.stack([wb[:, 2], -wb[:, 0], -wb[:, 1]], 1))   # aero frame
    # Euler ZYX of the FLU body in the z-up world (degenerate at +-90 pitch:
    # the hover; use the quaternion/3D panel there)
    roll = np.degrees(np.arctan2(Rfg[:, 2, 1], Rfg[:, 2, 2]))
    pitch = np.degrees(-np.arcsin(np.clip(Rfg[:, 2, 0], -1, 1)))
    yaw = np.degrees(np.arctan2(Rfg[:, 1, 0], Rfg[:, 0, 0]))
    nose_up = np.degrees(np.arcsin(np.clip(Rfg[:, 2, 0], -1, 1)))
    return dict(Rfg=Rfg, quat=rot_to_quat(Rfg), pos=pos, vel=vel, pqr=pqr,
                euler=np.stack([roll, -pitch, yaw], 1), nose_up=nose_up)


# --- scene ------------------------------------------------------------------------

def wing_triangles():
    """Planform (flat, chord plane) in FLU body coordinates about the CG."""
    with open(AS_BUILT) as f:
        d = json.load(f)
    semi, rhw = 0.5 * d["span"], d["rootHalfWidth"]
    cr, ct, cg = d["rootChord"], d["tipChord"], d["cgX"]
    tan_le = np.tan(np.radians(d["leSweepDeg"]))

    def le_te(ay):                       # chordwise stations aft of root LE
        t = np.clip((ay - rhw) / max(semi - rhw, 1e-9), 0, 1)
        le = tan_le * max(ay - rhw, 0.0)
        return le, le + cr + (ct - cr) * t

    # the hinge, straight from xHinge of the chord at the elevon's inboard end
    # to xHingeOuter at its outboard end
    e0, e1 = d["elevonInboardY"], d["elevonOutboardY"]
    (l0, t0), (l1, t1) = le_te(e0), le_te(e1)
    h0 = l0 + d["xHinge"] * (t0 - l0)
    h1 = l1 + d.get("xHingeOuter", d["xHinge"]) * (t1 - l1)
    hinge = lambda ay: h0 + (h1 - h0) * (ay - e0) / max(e1 - e0, 1e-9)

    def pt(x_aft, y_right):              # aero x = cgX - x_aft; FLU y = -y_right
        return (cg - x_aft, -y_right, 0.0)

    wing, flaps = [], []
    stations = np.linspace(0.0, semi, 12)
    for side in (-1, 1):
        for a, b in zip(stations[:-1], stations[1:]):
            (lea, tea), (leb, teb) = le_te(a), le_te(b)
            ya, yb = side * a, side * b
            in_flap = d["elevonInboardY"] <= 0.5 * (a + b) <= d["elevonOutboardY"]
            ha = hinge(a) if in_flap else tea
            hb = hinge(b) if in_flap else teb
            wing += [pt(lea, ya), pt(leb, yb), pt(hb, yb), pt(lea, ya), pt(hb, yb), pt(ha, ya)]
            if in_flap:
                flaps += [pt(ha, ya), pt(hb, yb), pt(teb, yb), pt(ha, ya), pt(teb, yb), pt(tea, ya)]
    motors = [(cg - d["motorXAft"], s * d["motorY"], -d["motorZ"]) for s in (-1, 1)]
    return wing, flaps, motors, d["propDiameter"]


def scene_for(frame, rgba, M):
    wing, flaps, motors, prop_d = wing_triangles()
    P3, C = M.Point3, M.Color
    color = C(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
    tri = lambda pts, col: M.TriangleListPrimitive(
        pose=M.Pose(position=M.Vector3(), orientation=M.Quaternion(w=1.0)),
        points=[P3(x=x, y=y, z=z) for x, y, z in pts], color=col)
    cubes = [M.CubePrimitive(
        pose=M.Pose(position=M.Vector3(x=x, y=y, z=z), orientation=M.Quaternion(w=1.0)),
        size=M.Vector3(x=0.004, y=prop_d, z=prop_d), color=C(r=0.3, g=0.3, b=0.3, a=0.35))
        for x, y, z in motors]
    nose = M.ArrowPrimitive(
        pose=M.Pose(position=M.Vector3(), orientation=M.Quaternion(w=1.0)),
        shaft_length=0.15, shaft_diameter=0.004, head_length=0.03, head_diameter=0.012,
        color=C(r=1.0, g=0.3, b=0.2, a=1.0)) if hasattr(M, "ArrowPrimitive") else None
    return M.SceneEntity(
        frame_id=frame, id=f"wing_{frame}", frame_locked=True,
        triangles=[tri(wing, color), tri(flaps, C(r=0.9, g=0.55, b=0.1, a=rgba[3]))],
        cubes=cubes, arrows=[nose] if nose is not None else [])


# --- MCAP -------------------------------------------------------------------------

def json_schema(name, sample):
    import foxglove

    def t(v):
        if isinstance(v, list):
            return {"type": "array", "items": {"type": "number"}}
        return {"type": "number"} if isinstance(v, (int, float)) else {"type": "string"}
    doc = {"title": name, "type": "object",
           "properties": {k: t(v) for k, v in sample.items()}}
    return foxglove.Schema(name=name, encoding="jsonschema", data=json.dumps(doc).encode())


def nearest_rotation(A):
    U, _, Vt = np.linalg.svd(A)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def write_mcap(out, frames, gps, truth_meta, truth):
    import foxglove
    from foxglove import messages as M
    from foxglove.channels import FrameTransformsChannel, SceneUpdateChannel

    ctx = foxglove.Context()
    writer = foxglove.open_mcap(out, allow_overwrite=True, context=ctx)
    tf_ch = FrameTransformsChannel("/tf", context=ctx)
    scene_ch = SceneUpdateChannel("/scene", context=ctx)

    # time base: wall clock at arm + FC clock since arm (sim), else FC clock
    wall0 = int(truth_meta["wall_start"]) * 10**9 if truth_meta else 0
    us0 = int(truth_meta["fc_us0"]) if truth_meta else 0
    ns_of_us = lambda us: wall0 + int(round((us - us0) * 1e3))

    def stamp(ns):
        return M.Timestamp(sec=ns // 10**9, nsec=ns % 10**9)

    first_ns = None
    if frames:
        msgs = [group_frame(r) for r in frames]
        ch = foxglove.Channel("/fc/blackbox", schema=json_schema("betaflight.Blackbox", msgs[0]),
                              message_encoding="json", context=ctx)
        for m in msgs:
            ns = ns_of_us(m["time"])
            first_ns = ns if first_ns is None else min(first_ns, ns)
            ch.log(m, log_time=ns)
    if gps:
        msgs = [group_frame(r) for r in gps]
        ch = foxglove.Channel("/fc/gps", schema=json_schema("betaflight.BlackboxGps", msgs[0]),
                              message_encoding="json", context=ctx)
        for m in msgs:
            ch.log(m, log_time=ns_of_us(m["time"]))

    if truth is not None:
        d = derive_truth(truth)
        t = truth["t"]
        ns = wall0 + np.round(t * 1e9).astype(np.int64)
        first_ns = int(ns[0]) if first_ns is None else min(first_ns, int(ns[0]))
        skip = {f"r{i}{j}" for i in range(3) for j in range(3)}
        step = max(1, int(round(1000 / TRUTH_HZ)))
        sample = None
        ch = None
        for k in range(0, len(t), step):
            m = {c: float(v[k]) for c, v in truth.items() if c not in skip}
            m.update(pos=d["pos"][k].tolist(), vel=d["vel"][k].tolist(),
                     quat=d["quat"][k].tolist(), pqr=d["pqr"][k].tolist(),
                     euler=d["euler"][k].tolist(), nose_up=float(d["nose_up"][k]),
                     height=float(d["pos"][k][2]))
            if "elevon_mx" in truth:      # what the airframe does on its own
                for ax in "xyz":
                    m[f"airframe_m{ax}"] = m[f"aero_m{ax}"] - m[f"elevon_m{ax}"]
            if ch is None:
                ch = foxglove.Channel("/sim/truth", schema=json_schema("wingsim.Truth", m),
                                           message_encoding="json", context=ctx)
            ch.log(m, log_time=int(ns[k]))

        # FC attitude (blackbox quaternion), interpolated onto the truth clock
        fc_q = None
        if frames:
            ft = np.array([float(r["time"]) for r in frames])
            fq = np.array([group_frame(r)["imuQuaternion"] for r in frames])
            fc_t = (ft - us0) * 1e-6
            fc_q = np.stack([np.interp(t, fc_t, fq[:, i]) for i in range(4)], 1)
            fc_q /= np.linalg.norm(fc_q, axis=1, keepdims=True)
            # Body axes agree (FLU), but the FC's earth frame is yawed from
            # this world (its heading zero is its own), so align the two over
            # the first 50 ms of the log; any later difference is the FC's.
            Rfc = quat_to_rot(fc_q)
            k0 = np.flatnonzero(t >= fc_t[0])[:50]
            if len(k0):
                B = nearest_rotation(np.mean(d["Rfg"][k0] @ np.transpose(Rfc[k0], (0, 2, 1)), 0))
                fc_q = rot_to_quat(B @ Rfc)
        tf_step = max(1, int(round(1000 / TF_HZ)))
        for k in range(0, len(t), tf_step):
            p, q = d["pos"][k], d["quat"][k]
            tfs = [M.FrameTransform(
                timestamp=stamp(int(ns[k])), parent_frame_id="world", child_frame_id="body",
                translation=M.Vector3(x=p[0], y=p[1], z=p[2]),
                rotation=M.Quaternion(w=q[0], x=q[1], y=q[2], z=q[3]))]
            if fc_q is not None:
                fq = fc_q[k]
                tfs.append(M.FrameTransform(
                    timestamp=stamp(int(ns[k])), parent_frame_id="world", child_frame_id="body_fc",
                    translation=M.Vector3(x=p[0], y=p[1], z=p[2]),
                    rotation=M.Quaternion(w=fq[0], x=fq[1], y=fq[2], z=fq[3])))
            tf_ch.log(M.FrameTransforms(transforms=tfs), log_time=int(ns[k]))

        path = d["pos"][:: max(1, len(t) // 4000)]
        trail = M.SceneEntity(
            frame_id="world", id="path",
            lines=[M.LinePrimitive(
                type=M.LinePrimitiveLineType.LineStrip, thickness=2.0, scale_invariant=True,
                pose=M.Pose(position=M.Vector3(), orientation=M.Quaternion(w=1.0)),
                points=[M.Point3(x=x, y=y, z=z) for x, y, z in path],
                color=M.Color(r=0.2, g=0.6, b=1.0, a=0.8))])
        ents = [scene_for("body", (0.95, 0.95, 0.95, 1.0), M), trail]
        if fc_q is not None:
            ents.append(scene_for("body_fc", (0.4, 1.0, 0.4, 0.35), M))
        scene_ch.log(M.SceneUpdate(entities=ents), log_time=first_ns)
    elif frames and "imuQuaternion[0]" in frames[0]:
        # a real-wing log: the FC's attitude is all there is, at the origin
        last = None
        for r in frames:
            m = group_frame(r)
            ns = ns_of_us(m["time"])
            if last is not None and ns - last < 10**9 // TF_HZ:
                continue
            last = ns
            w, x, y, z = m["imuQuaternion"]
            tf_ch.log(M.FrameTransforms(transforms=[M.FrameTransform(
                timestamp=stamp(ns), parent_frame_id="world", child_frame_id="body_fc",
                translation=M.Vector3(), rotation=M.Quaternion(w=w, x=x, y=y, z=z))]),
                log_time=ns)
        scene_ch.log(M.SceneUpdate(entities=[scene_for("body_fc", (0.95, 0.95, 0.95, 1.0), M)]),
                     log_time=first_ns)
    writer.close()


def convert(target, wait=False):
    if os.path.isdir(target):
        bbl, truth_path = os.path.join(target, "fc.bbl"), os.path.join(target, "truth.bin")
        if wait:
            wait_stable(bbl)
        logs = decode_bbl(bbl) if os.path.exists(bbl) and os.path.getsize(bbl) > 0 else []
        meta, truth = read_truth(truth_path) if os.path.exists(truth_path) else (None, None)
        if truth is not None and len(truth["t"]) == 0:
            meta, truth = None, None
        main, gps = logs[0] if logs else ([], [])
        out = os.path.join(target, "flight.mcap")
        write_mcap(out, main, gps, meta, truth)
        print(f"wrote {out}: {len(main)} blackbox frames, "
              f"{0 if truth is None else len(truth['t'])} truth rows")
        return [out]
    outs = []
    logs = decode_bbl(target)
    stem = os.path.splitext(target)[0]
    for i, (main, gps) in enumerate(logs, 1):
        out = f"{stem}.{i:02d}.mcap" if len(logs) > 1 else f"{stem}.mcap"
        write_mcap(out, main, gps, None, None)
        print(f"wrote {out}: {len(main)} blackbox frames")
        outs.append(out)
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", help="sim flight folder, or a .bbl/.BFL file")
    ap.add_argument("--wait", action="store_true",
                    help="wait for Betaflight to finish writing fc.bbl")
    args = ap.parse_args()
    if not convert(os.path.expanduser(args.target), wait=args.wait):
        sys.exit("nothing converted")


if __name__ == "__main__":
    main()
