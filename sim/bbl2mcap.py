"""Blackbox (+ sim truth) to MCAP, for Foxglove.

    uv run --with foxglove-sdk python -m sim.bbl2mcap sim/logs/20261019_120000
    uv run --with foxglove-sdk python -m sim.bbl2mcap ~/Downloads/LOG00012.BFL
    uv run --with foxglove-sdk python -m sim.bbl2mcap LOG.BBL --index 16 --plan x.plan
    uv run --with foxglove-sdk python -m sim.bbl2mcap LAP.npz ACRO.f0.csv --out DIR

A sim flight folder (written by the front end, sim/frontend/flightlog.h)
holds fc.bbl, Betaflight's own blackbox, and truth.bin, the sim's ground
truth at every 1 ms physics step; both are on the FC clock, so they line up
exactly.  A bare .bbl/.BFL (e.g. from the real wing) converts on its own, one
MCAP per log in the file.  The front end runs this automatically on disarm
(--wait: until Betaflight has finished writing fc.bbl).

A flight of the firmware in SITL (sim.rl.puffer.sitl_flight's SITL_FLIGHT_NPZ,
sitl_acro's --save csv) comes out as a real log does: the same topics, frames,
fields and units, so sim/foxglove/wing_flight_layout.json opens both.  What
differs: the attitude and position in /tf and the GPS fixes are the true ones;
what SITL does not log (battery, PID terms, imuQuaternion ...) is absent;
setpoint is there in acro only; debug[3] is the heading's error; /sim/truth is
there too, with the elevons' actual angles and the INS's error.

Topics
  /fc/blackbox   every blackbox frame: PID terms (axisP/I/D/F), setpoint,
                 rcCommand, gyroADC (deg/s, FLU: [0] roll right +, [1] = -q,
                 [2] = -r), motor, servo, imuQuaternion (w, x, y, z), flight
                 mode flags ...
  /fc/location   the GPS fixes as foxglove.LocationFix, for the Map panel
  /world/origin  world's origin (the first fix) as foxglove.LocationFix, at
                 1 Hz: in the 3D panel set Frame > Location topic to it and
                 ENU frame to world, then add a map layer (satellite).  Its
                 altitude is the GPS's (MSL), not WGS 84 ellipsoidal
  /fc/gps        blackbox GPS frames, if any, plus enu (m from the first fix:
                 east, north, up) and alt_m.  GPS_altitude is 0.1 m and
                 GPS_velned cm/s on this firmware, whatever the decoder's
                 header says
  /sim/truth     sim ground truth: position, attitude, body rates (pqr),
                 airspeed, alpha/beta, moments about the CG -- aero_m* (all
                 strip aerodynamics) = elevon_m* (the elevons' share) +
                 airframe_m* (the rest), prop_m* (thrust, reaction, gyro) --
                 elevons, thrust, stalled strips per side ...
  /tf            world -> body (truth) and world -> body_fc (the FC's own
                 attitude estimate, drawn at the true position; on a real
                 log, at the GPS position, interpolated to 100 Hz)
                 and, on a real log, body_fc -> elevon_left / elevon_right,
                 the deflections commanded by the servo pulses
  /scene         wing planform in body and body_fc; flight path in world.  A
                 real log has the CAD model instead (--wing, built by
                 sim/foxglove_model.py), with moving elevons
  /mission       --plan: the QGroundControl mission, its waypoints and course

Frames: world is x = launch heading, y = left, z = up (a sim flight) or
x = east, y = north, z = up from the first GPS fix (a real log, the FC's
heading turned onto the GPS ground track); body is x = nose,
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
R_EARTH = 6371000.0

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

def with_gps_home(src, dst):
    """Copy a blackbox file, giving every log that has GPS frames a zero home.

    blackbox_decode drops every GPS frame until it has seen a home frame, and
    Betaflight writes none until it sets home (at arming, with a fix of
    enough satellites), so a weak-fix flight comes out with no GPS at all.
    Betaflight logs each coordinate as fix - home, and home is zero until it
    is set, so a zero home decodes those frames as the absolute fix; a real
    home frame later in the log replaces it.  The decoder only takes the
    home frame once it is out of the ASCII header (a byte 'H' there is read as
    another header line), so a sync-beep event at time 0 goes first: the
    main-stream CSV comes out unchanged.  Returns whether anything was added."""
    with open(src, "rb") as f:
        data = f.read()
    marker = b"H Product:"
    starts = []
    i = data.find(marker)
    while i >= 0:
        starts.append(i)
        i = data.find(marker, i + 1)
    out, prev, added = bytearray(), 0, False
    for s in starts:
        i, has_gps = s, False
        while data.startswith(b"H ", i):
            nl = data.find(b"\n", i)
            if nl < 0:
                break
            has_gps |= data.startswith(b"H Field G name:", i)
            i = nl + 1
        if has_gps:
            # E, SYNC_BEEP (0), time 0; H, home lat, lon, alt, epoch all 0
            out += data[prev:i] + b"E\x00\x00" + b"H\x00\x00\x00\x00"
            prev, added = i, True
    out += data[prev:]
    with open(dst, "wb") as f:
        f.write(out)
    return added


def decode_bbl(path):
    """[(main_rows, gps_rows)] per log in the file; rows are dicts."""
    exe = find_decoder()
    if exe is None:
        print("blackbox_decode not found; skipping the blackbox", file=sys.stderr)
        return []
    work = tempfile.mkdtemp(prefix="bbl2mcap_")
    stem = os.path.splitext(os.path.basename(path))[0]
    homed = os.path.join(work, os.path.basename(path))
    if with_gps_home(path, homed):
        path = homed
    # rotation stays raw: Betaflight logs gyro/setpoint in deg/s already, and
    # the SITL's gyro_scale header would rescale them to nonsense
    subprocess.run([exe, "--unit-frame-time", "us",
                    "--unit-vbat", "V", "--unit-amperage", "A", "--output-dir", work,
                    path], capture_output=True, text=True)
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


FLAGS = {"flightModeFlags", "stateFlags", "failsafePhase", "flightModeFlags2"}


def group_frame(row):
    """{'axisP[0]': .., 'axisP[1]': ..} -> {'axisP': [.., ..]}; flags stay strings."""
    out, arrays = {}, {}
    for k, v in row.items():
        if k.endswith("]") and "[" in k:
            base, idx = k[:-1].split("[")
            arrays.setdefault(base, {})[int(idx)] = num(v)
        elif k in FLAGS:                # "0" when none is set: a string too, one type per field
            out[k] = v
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


def model_scene(name, M):
    """The CAD model (sim/foxglove_model.py), one entity per moving part; None if not built."""
    from sim.foxglove_model import MODELS
    ents = []
    for part, frame in (("body", "body_fc"), ("elevon_left", "elevon_left"), ("elevon_right", "elevon_right")):
        path = os.path.join(MODELS, name, f"{part}.glb")
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            data = f.read()
        ents.append(M.SceneEntity(
            frame_id=frame, id=f"model_{part}", frame_locked=True,
            models=[M.ModelPrimitive(
                pose=M.Pose(position=M.Vector3(), orientation=M.Quaternion(w=1.0)),
                scale=M.Vector3(x=1.0, y=1.0, z=1.0), media_type="model/gltf-binary", data=data)]))
    return ents


def hinge_tfs(name, deg):
    """deg[n, 2], left and right, + trailing edge down -> {side: (hinge point, quaternions wxyz[n, 4])}
    in FLU body axes."""
    from sim.foxglove_model import geometry
    hinge, out = geometry(name)[2], {}
    for i, side in enumerate(("left", "right")):
        half = np.radians(deg[:, i]) / 2
        point, ax = hinge[side]
        out[side] = (point, np.c_[np.cos(half), np.sin(half)[:, None] * ax])
    return out


def elevon_tfs(name, servo):
    """hinge_tfs of the commanded deflections: servo[n, 8] us, Betaflight's servo[2] / servo[3] the left /
    right elevon."""
    from sim.foxglove_model import geometry
    sv = geometry(name)[0]["servo"]
    return hinge_tfs(name, (servo[:, 2:4] - sv["centerUs"]) * sv["degPerUs"] * np.array([sv["signL"], sv["signR"]]))


# --- SITL flights of the firmware -------------------------------------------------

# simitl-wing's world (x west, y up, z north) -> ENU
SITL_ENU = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
SITL_ORIGIN = (48.4208769, 10.7112636, 0.0)     # SimITL's GpsData default: its world's origin
SITL_MOTOR_POLES = 12
SITL_GPS_HZ = 10


def body_pqr(t, R):
    """Aero body rates (deg/s) from the attitudes R[n, 3, 3] (FLU -> world), by central differences."""
    w = np.zeros((len(t), 3))
    dR = np.einsum("nji,njk->nik", R[:-2], R[2:])
    A = 0.5 * (dR - np.transpose(dR, (0, 2, 1)))
    w[1:-1] = np.stack([A[:, 2, 1], -A[:, 0, 2], -A[:, 1, 0]], 1) / (t[2:] - t[:-2])[:, None]
    return np.degrees(w)


def stick_rate(s):
    """The rates set on the FC (ACTUAL: centre 70, max 400 deg/s)."""
    return np.sign(s) * (70.0 * np.abs(s) + 330.0 * s * s)


def read_sitl(path):
    """A simitl-wing `flight` log, as the blackbox of the real wing would have it:
    dict(frames, gps: rows as decode_bbl's; quat, pos: the true pose at each frame; truth: /sim/truth's
    messages; mission: the course's waypoints, ENU m, or None)."""
    if path.endswith(".npz"):
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
    else:
        with open(path) as f:
            lines = f.read().splitlines()
        h = next(i for i, l in enumerate(lines) if l.startswith("t,armed"))
        cols = lines[h].split(",")
        a = np.array([[float(v) for v in l.split(",")] for l in lines[h + 1:]
                      if l[:1].isdigit() and l.count(",") == len(cols) - 1])
        d = {c: a[:, i] for i, c in enumerate(cols)}
    W = d.pop("W", None)
    keep = np.r_[True, np.diff(d["t"]) > 0]
    d = {k: v[keep] for k, v in d.items()}
    c3 = lambda *k: np.stack([d[i] for i in k], 1)
    t, n = d["t"], len(d["t"])
    R = SITL_ENU @ np.stack([d[f"r{i}{j}"] for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3) @ P
    pos, vel, wind = (c3(*k) @ SITL_ENU.T for k in (("posx", "posy", "posz"), ("vx", "vy", "vz"),
                                                    ("windx", "windy", "windz")))
    pqr, quat = body_pqr(t, R), rot_to_quat(R)
    dbg = np.stack([d[f"dbg{i}"] for i in range(8)], 1)
    state = dbg[:, 4].astype(int)
    ins_run = state // 100 % 10 == 3
    acro = (state % 10 == 1) & (state // 1000 % 10 == 1)
    err = np.where(ins_run[:, None], dbg[:, :3], 0.0)      # cm, SITL logs the INS's error ...
    dbg[:, :3] += np.where(ins_run[:, None], 100.0 * c3("posx", "posy", "posz"), 0.0)   # ... the FC its position
    us = np.round(t * 1e6)

    frames, truth = [], []
    for k in range(n):
        rc6 = d["rc6"][k]
        f = {"time": us[k], "flightModeFlags": "ARM" if d["armed"][k] else "0",
             "flightModeFlags2": "RNN" if rc6 > 0.5 else "BOX54" if rc6 > -0.5 else "0"}
        # FLU (p, -q, -r), as the FC's gyro; the elevons on servo 2 / 3, motor 0 the right one
        f.update({f"gyroADC[{i}]": s * pqr[k, i] for i, s in enumerate((1, -1, -1))})
        if acro[k]:
            f.update({f"setpoint[{i}]": v for i, v in enumerate(
                (stick_rate(d["rc0"][k]), stick_rate(d["rc1"][k]), -stick_rate(d["rc3"][k])))})
        f.update({f"debug[{i}]": dbg[k, i] for i in range(8)})
        f.update({f"motor[{i}]": 48.0 + 1999.0 * d[f"m{i}"][k] for i in (0, 1)})         # DShot
        f.update({f"servo[{i}]": 1500.0 for i in range(8)})
        f["servo[2]"], f["servo[3]"] = d["sv0"][k], d["sv1"][k]
        f.update({f"eRPM[{i}]": d[f"rpm{i}"][k] * SITL_MOTOR_POLES / 200.0 for i in (0, 1)})
        frames.append(f)
        nose = float(np.degrees(np.arcsin(np.clip(R[k, 2, 0], -1, 1))))
        truth.append(dict(
            time=float(us[k]), pos=pos[k].tolist(), vel=vel[k].tolist(), quat=quat[k].tolist(), pqr=pqr[k].tolist(),
            nose_up=nose, height=float(pos[k, 2]), airspeed=float(np.linalg.norm(vel[k] - wind[k])), wind=wind[k].tolist(),
            elevon_l=float(d["elevL"][k]), elevon_r=float(d["elevR"][k]), rc=[float(d[f"rc{i}"][k]) for i in (0, 1, 2, 3, 6)],
            ground=float(d["ground"][k]), ins_err_m=(err[k] @ SITL_ENU.T / 100.0).tolist(),
            heading_err_deg=float(dbg[k, 3] / 10.0) if ins_run[k] else 0.0))

    gps, lat0, lon0 = [], *SITL_ORIGIN[:2]
    for k in range(0, n, max(1, int(round(1 / SITL_GPS_HZ / np.median(np.diff(t)))))):
        (e, no, u), (ve, vn, vu) = pos[k], vel[k]
        gps.append({"time": us[k], "GPS_numSat": 20.0, "GPS_altitude": 10.0 * u,
                    "GPS_speed": float(np.hypot(ve, vn)), "GPS_ground_course": float(np.degrees(np.arctan2(ve, vn)) % 360),
                    "GPS_coord[0]": lat0 + np.degrees(no / R_EARTH),
                    "GPS_coord[1]": lon0 + np.degrees(e / (R_EARTH * np.cos(np.radians(lat0)))),
                    "GPS_velned[0]": 100.0 * vn, "GPS_velned[1]": 100.0 * ve, "GPS_velned[2]": -100.0 * vu})
    return dict(frames=frames, gps=gps, quat=quat, pos=pos, truth=truth,
                mission=None if W is None else [tuple(map(float, w)) for w in W @ SITL_ENU.T])


def plan_waypoints(path, origin, ground_alt):
    """The .plan's waypoints in m from the first GPS fix (east, north, up).  Heights relative to home
    are above ground_alt (m, GPS altitude), or above the first fix if that is None."""
    lat0, lon0, alt0 = origin
    ground = alt0 if ground_alt is None else ground_alt
    with open(path) as f:
        items = json.load(f)["mission"]["items"]
    out = []
    for it in items:
        if it.get("command") != 16 or it.get("type") != "SimpleItem":      # MAV_CMD_NAV_WAYPOINT
            continue
        lat, lon, alt = it["params"][4:7]
        up = alt - alt0 + (0.0 if it["frame"] in (0, 5) else ground)       # 0, 5: absolute
        out.append((np.radians(lon - lon0) * R_EARTH * np.cos(np.radians(lat0)),
                    np.radians(lat - lat0) * R_EARTH, up))
    return out


def mission_scene(wps, M):
    pose = lambda x=0.0, y=0.0, z=0.0: M.Pose(position=M.Vector3(x=x, y=y, z=z),
                                              orientation=M.Quaternion(w=1.0))
    amber = M.Color(r=1.0, g=0.7, b=0.1, a=0.9)
    names = {}
    for i, p in enumerate(wps):                 # a course that returns to its start: one label
        names.setdefault(p, []).append(str(i))
    return M.SceneEntity(
        frame_id="world", id="mission",
        lines=[M.LinePrimitive(type=M.LinePrimitiveLineType.LineStrip, thickness=2.0,
                               scale_invariant=True, pose=pose(), color=amber,
                               points=[M.Point3(x=x, y=y, z=z) for x, y, z in wps])],
        spheres=[M.SpherePrimitive(pose=pose(*p), size=M.Vector3(x=1.0, y=1.0, z=1.0), color=amber)
                 for p in names],
        texts=[M.TextPrimitive(pose=pose(p[0], p[1], p[2] + 1.5), billboard=True, font_size=14.0,
                               scale_invariant=True, color=amber, text="WP " + " / ".join(n))
               for p, n in names.items()])


# --- MCAP -------------------------------------------------------------------------

def json_schema(name, *samples):
    """The schema of messages with any of the samples' fields."""
    import foxglove
    sample = {k: v for m in samples for k, v in m.items()}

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


def gps_track(gps, origin=None):
    """GPS rows with a fix -> (time us, enu m from the origin (lat, lon, alt m; the first fix), speed m/s,
    ground course deg), or None."""
    rows = [r for r in gps
            if num(r.get("GPS_coord[0]", 0)) and num(r.get("GPS_coord[1]", 0))]
    if len(rows) < 2:
        return None
    col = lambda k: np.array([float(r[k]) for r in rows])
    lat, lon = col("GPS_coord[0]"), col("GPS_coord[1]")
    lat0, lon0, alt0 = origin or (float(lat[0]), float(lon[0]), 0.1 * float(col("GPS_altitude")[0]))
    north = np.radians(lat - lat0) * R_EARTH
    east = np.radians(lon - lon0) * R_EARTH * np.cos(np.radians(lat0))
    alt = col("GPS_altitude")                                    # 0.1 m units
    up = (alt - (10.0 * alt0 if origin else alt[0])) * 0.1
    return dict(t=col("time"), enu=np.stack([east, north, up], 1),
                speed=col("GPS_speed"), course=col("GPS_ground_course"),
                origin=(lat0, lon0, alt0))


def yaw_to_track(t_us, q, trk, min_speed=5.0):
    """Yaw (rad) that turns the FC's earth frame onto ENU, from its heading
    against the GPS ground course while moving; and how well they agree
    (1 = the same offset throughout).  Wind crab is left in the offset."""
    k = trk["speed"] >= min_speed
    if k.sum() < 10:
        return None, 0.0
    R = quat_to_rot(q[np.clip(np.searchsorted(t_us, trk["t"][k]), 0, len(t_us) - 1)])
    yaw_fc = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    track = np.radians(90.0 - trk["course"][k])          # ENU, from east, CCW
    d = track - yaw_fc
    s, c = np.sin(d).mean(), np.cos(d).mean()
    return float(np.arctan2(s, c)), float(np.hypot(s, c))


def write_mcap(out, frames, gps, truth_meta, truth, wing=None, plan=None, ground_alt=None, sitl=None):
    """sitl: read_sitl's flight, whose frames and gps are given; its pose stands for the FC's."""
    import foxglove
    from foxglove import messages as M
    from foxglove.channels import FrameTransformsChannel, LocationFixChannel, SceneUpdateChannel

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
        ch = foxglove.Channel("/fc/blackbox", schema=json_schema("betaflight.Blackbox", *msgs),
                              message_encoding="json", context=ctx)
        for m in msgs:
            ns = ns_of_us(m["time"])
            first_ns = ns if first_ns is None else min(first_ns, ns)
            ch.log(m, log_time=ns)
    trk = gps_track(gps, SITL_ORIGIN if sitl else None) if gps else None
    if gps:
        msgs = [group_frame(r) for r in gps]
        for m in msgs:
            m["alt_m"] = 0.1 * m.get("GPS_altitude", 0.0)
            m["enu"] = [0.0, 0.0, 0.0]
        if trk is not None:
            at = {t: p for t, p in zip(trk["t"], trk["enu"].tolist())}
            for m in msgs:
                m["enu"] = at.get(float(m["time"]), m["enu"])
        ch = foxglove.Channel("/fc/gps", schema=json_schema("betaflight.BlackboxGps", msgs[0]),
                              message_encoding="json", context=ctx)
        for m in msgs:
            ch.log(m, log_time=ns_of_us(m["time"]))
        # the same fixes as foxglove.LocationFix, for the Map panel
        loc_ch = LocationFixChannel("/fc/location", context=ctx)
        for m in msgs:
            lat, lon = m.get("GPS_coord", [0.0, 0.0])[:2]
            if not (lat and lon):
                continue
            ns = ns_of_us(m["time"])
            vn, ve, vd = (0.01 * v for v in m.get("GPS_velned", [0.0, 0.0, 0.0]))
            loc_ch.log(M.LocationFix(
                timestamp=stamp(ns), frame_id="body_fc",
                latitude=lat, longitude=lon, altitude=m["alt_m"],
                position_covariance_type=M.LocationFixPositionCovarianceType.Unknown,
                heading=float(np.radians(m.get("GPS_ground_course", 0.0))),
                velocity=M.Vector3(x=ve, y=vn, z=-vd)), log_time=ns)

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
    elif frames and (sitl or "imuQuaternion[0]" in frames[0]):
        # a real-wing log: the FC's attitude, at the GPS position if there is one (SITL: the true pose)
        ft = np.array([float(r["time"]) for r in frames])
        fq = sitl["quat"] if sitl else np.array([group_frame(r)["imuQuaternion"] for r in frames])
        keep, last = [], None
        for i, us in enumerate(ft):
            ns = ns_of_us(us)
            if last is None or ns - last >= 10**9 // TF_HZ:
                keep.append(i)
                last = ns
        ft, fq = ft[keep], fq[keep]
        pos = sitl["pos"][keep] if sitl else np.zeros((len(ft), 3))
        model = model_scene(wing, M) if wing else None
        if wing and model is None:
            print(f"  no model for {wing}: build it with sim.foxglove_model; drawing the planform")
        ents = model or [scene_for("body_fc", (0.95, 0.95, 0.95, 1.0), M)]
        elevons = {}
        if model and "servo[3]" in frames[0]:
            elevons = elevon_tfs(wing, np.array([group_frame(frames[i])["servo"] for i in keep]))
        if trk is not None and not sitl:
            # held at the first / last fix outside the track
            pos = np.stack([np.interp(ft, trk["t"], trk["enu"][:, i]) for i in range(3)], 1)
            yaw, agree = yaw_to_track(ft, fq, trk)
            if yaw is not None:
                c, s = np.cos(yaw), np.sin(yaw)
                fq = rot_to_quat(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ quat_to_rot(fq))
                print(f"  FC heading turned {np.degrees(yaw):+.1f} deg onto the GPS track "
                      f"(agreement {agree:.2f})")
            else:
                print("  too little GPS motion to align the FC heading; left as logged")
        if trk is not None:
            # world's origin on the globe, for the 3D panel's map layers:
            # repeated so it is there wherever playback starts
            lat0, lon0, alt0 = trk["origin"]
            origin_ch = LocationFixChannel("/world/origin", context=ctx)
            for us in np.arange(ft[0], ft[-1] + 1, 1e6):
                ns = ns_of_us(us)
                origin_ch.log(M.LocationFix(
                    timestamp=stamp(ns), frame_id="world",
                    latitude=lat0, longitude=lon0, altitude=alt0,
                    position_covariance_type=M.LocationFixPositionCovarianceType.Unknown),
                    log_time=ns)
            path = trk["enu"][:: max(1, len(trk["t"]) // 4000)]
            ents.append(M.SceneEntity(
                frame_id="world", id="path",
                lines=[M.LinePrimitive(
                    type=M.LinePrimitiveLineType.LineStrip, thickness=2.0, scale_invariant=True,
                    pose=M.Pose(position=M.Vector3(), orientation=M.Quaternion(w=1.0)),
                    points=[M.Point3(x=x, y=y, z=z) for x, y, z in path],
                    color=M.Color(r=0.2, g=0.6, b=1.0, a=0.8))]))
        wps = sitl["mission"] if sitl else None
        if plan and trk is not None:
            wps = plan_waypoints(plan, trk["origin"], ground_alt)
        elif plan:
            print("  no GPS track: the mission is left out")
        if wps:
            SceneUpdateChannel("/mission", context=ctx).log(
                M.SceneUpdate(entities=[mission_scene(wps, M)]), log_time=first_ns)
        if sitl:
            ch = foxglove.Channel("/sim/truth", schema=json_schema("wingsim.Truth", sitl["truth"][0]),
                                  message_encoding="json", context=ctx)
            for m in sitl["truth"]:
                ch.log(m, log_time=ns_of_us(m["time"]))

        def tf(ns, parent, child, p, q):
            return M.FrameTransform(
                timestamp=stamp(ns), parent_frame_id=parent, child_frame_id=child,
                translation=M.Vector3(x=p[0], y=p[1], z=p[2]),
                rotation=M.Quaternion(w=q[0], x=q[1], y=q[2], z=q[3]))
        for i, us in enumerate(ft):
            ns = ns_of_us(us)
            tf_ch.log(M.FrameTransforms(transforms=[tf(ns, "world", "body_fc", pos[i], fq[i])] + [
                tf(ns, "body_fc", f"elevon_{side}", p, q[i]) for side, (p, q) in elevons.items()]),
                log_time=ns)
        scene_ch.log(M.SceneUpdate(entities=ents), log_time=first_ns)
    writer.close()


def convert(target, wait=False, index=None, wing=None, plan=None, ground_alt=None, out_dir=None):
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
    stem = os.path.splitext(target)[0]
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.join(out_dir, os.path.basename(stem))
    if target.endswith((".npz", ".csv")):
        d, out = read_sitl(target), f"{stem}.mcap"
        write_mcap(out, d["frames"], d["gps"], None, None, wing, plan, ground_alt, sitl=d)
        print(f"wrote {out}: {len(d['frames'])} SITL frames")
        return [out]
    logs = decode_bbl(target)
    for i, (main, gps) in enumerate(logs, 1):
        if index is not None and i != index:
            continue
        out = f"{stem}.{i:02d}.mcap" if len(logs) > 1 else f"{stem}.mcap"
        write_mcap(out, main, gps, None, None, wing, plan, ground_alt)
        print(f"wrote {out}: {len(main)} blackbox frames")
        outs.append(out)
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", nargs="+", help="sim flight folder, a .bbl/.BFL file, or a SITL flight's .npz/.csv")
    ap.add_argument("--out", help="logs and SITL flights: the folder for the MCAPs (default: beside the log)")
    ap.add_argument("--wait", action="store_true",
                    help="wait for Betaflight to finish writing fc.bbl")
    ap.add_argument("--index", type=int, help="only this log of a .bbl (1 = the first)")
    ap.add_argument("--wing", default="pod_abs_trim",
                    help="real logs and SITL flights: the CAD model to draw, from sim/foxglove/models ('' = the planform)")
    ap.add_argument("--plan", help="real logs and SITL flights: a QGroundControl .plan to draw")
    ap.add_argument("--ground-alt", type=float,
                    help="GPS altitude (m) the plan's heights are above: home when it was uploaded "
                         "(default: the log's first fix)")
    args = ap.parse_args()
    for target in args.target:
        if not convert(os.path.expanduser(target), args.wait, args.index, args.wing,
                       args.plan and os.path.expanduser(args.plan), args.ground_alt,
                       args.out and os.path.expanduser(args.out)):
            sys.exit(f"nothing converted: {target}")


if __name__ == "__main__":
    main()
