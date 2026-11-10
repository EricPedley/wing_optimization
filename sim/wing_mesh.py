"""A simplified 3D model of a wing, generated from the parameters the physics
flies (sim/as_built.json or a sim/wings/*.json variant), for the front end.

    uv run python -m sim.wing_mesh sim/wings/sweep20.json [out_dir]

The flight model already knows the wing completely -- planform, sweep,
thickness, the camber blend and twist along the span, where the elevons are
-- so the model is built from exactly that, with the design optimizer's own
section (airfoil_model.thickness_at / camber_line).  Nothing is drawn that the
physics does not fly, and every variant looks like what it is.

Writes, like `sim/as_built.py --fetch` does for the CAD:
  body_right.stl     right half of the airframe minus the elevon (the front
                     end mirrors it for the left)
  elevon_right.stl   the right elevon
in the CAD frame (m, x forward, y left, z up, origin at the root leading
edge), and returns the hinge line in the as_built.json "hinge" convention
(aero frame, a point on the line and an axis pointing to the aircraft's
right), so the elevons turn about the line the physics hinges them on.
Motors, props and the pod are not included: the front end draws its own.
"""

import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

N_CHORD = 28          # points per surface, cosine-spaced (fine at the nose)
N_SPAN = 24           # span stations, plus the elevon edges
BOOM_D = 0.011        # motor boom diameter, m (airfoil_model.BOOM_DIAMETER)
BOOM_SIDES = 12


def _section_fns():
    import airfoil.airfoil_model as am
    th = lambda x, t: np.asarray(am.thickness_at(x, t), float)
    cb = lambda x, a1, a2: np.asarray(am.camber_line(x, a1, a2), float)
    return th, cb


def _pw(u, ub, root, brk, tip):
    """Piecewise linear in u through (0, root), (ub, brk), (1, tip)."""
    if u > ub:
        return brk + (tip - brk) * (u - ub) / max(1.0 - ub, 1e-9)
    return root + (brk - root) * u / max(ub, 1e-9)


def section_geom(d, ay):
    """(chord, thickness ratio, a1, a2, twist rad, leading edge aft, leading
    edge height) at |y| = ay, as the physics lays out its strips: linear root
    to tip, or through the "break" section on two panels."""
    semi = 0.5 * d["span"]
    rhw = d["rootHalfWidth"]
    t = float(np.clip((ay - rhw) / max(semi - rhw, 1e-9), 0.0, 1.0))
    n = d.get("camberBlendExponent", 1.0)
    c = d["camber"]
    b = d.get("break", {})
    tb = b.get("t", 0.5)
    lin = lambda r, e, u=tb: r + (e - r) * u
    cb_w, cb_b = t ** n, tb ** n
    chord = _pw(t, tb, d["rootChord"], b.get("chord", lin(d["rootChord"], d["tipChord"])), d["tipChord"])
    tc = _pw(t, tb, d["thicknessRatioRoot"],
             b.get("thicknessRatio", lin(d["thicknessRatioRoot"], d["thicknessRatioTip"])),
             d["thicknessRatioTip"])
    a1 = _pw(cb_w, cb_b, c["a1Root"], b.get("a1", lin(c["a1Root"], c["a1Tip"], cb_b)), c["a1Tip"])
    a2 = _pw(cb_w, cb_b, c["a2Root"], b.get("a2", lin(c["a2Root"], c["a2Tip"], cb_b)), c["a2Tip"])
    # incidence on the twist's t^n scale (wing_config.Params), height linear
    ne = d.get("twistExponent", 1.0)
    tw_r, tw_t = d.get("twistRootDeg", 0.0), d.get("twistTipDeg", 0.0)
    twist = np.radians(_pw(t ** ne, tb ** ne, tw_r, b.get("twistDeg", lin(tw_r, tw_t, tb ** ne)), tw_t))
    z = _pw(t, tb, 0.0, b.get("z", 0.0), d.get("tipZ", 0.0))
    yt, yb = max(ay - rhw, 0.0), tb * (semi - rhw)
    le = (np.tan(np.radians(d["leSweepDeg"])) * min(yt, yb)
          + np.tan(np.radians(b.get("leSweepOuterDeg", d["leSweepDeg"]))) * max(yt - yb, 0.0))
    return chord, tc, a1, a2, twist, le, z


def station(d, ay, xs, th, cb):
    """Upper and lower surface points (CAD frame) of the section at |y| = ay
    on the right wing, for chord fractions xs."""
    chord, tc, a1, a2, twist, le, z0 = section_geom(d, ay)

    zc = cb(xs, a1, a2)
    ht = 0.5 * th(xs, tc)
    out = []
    for z in (zc + ht, zc - ht):
        # chordwise (aft) and up, in chords; twist turns the section about its
        # quarter chord, nose up for positive twist
        xa, za = xs - 0.25, z
        xr = xa * np.cos(twist) + za * np.sin(twist)
        zr = -xa * np.sin(twist) + za * np.cos(twist)
        aft = le + (0.25 + xr) * chord
        out.append(np.stack([-aft, np.full_like(xs, -ay), z0 + zr * chord], 1))
    return out[0], out[1]


def _loft(rows_a, rows_b):
    """Quads between two matching point rows -> triangles."""
    tris = []
    for i in range(len(rows_a) - 1):
        p, q, r, s = rows_a[i], rows_a[i + 1], rows_b[i + 1], rows_b[i]
        tris += [(p, q, r), (p, r, s)]
    return tris


def _cap(upper, lower, flip=False):
    """Close a section (upper and lower rows sharing their end points)."""
    ring = np.vstack([upper, lower[::-1][1:-1]])
    c = ring.mean(0)
    tris = [(c, ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]
    return [(a, cc, b) for a, b, cc in tris] if flip else tris


def _panel(d, ays, x0, x1, th, cb, close_front=False, close_back=False):
    """Surface of the chordwise band [x0(ay), x1(ay)] (chord fractions, may
    vary along the span) between span stations ays."""
    beta = np.linspace(0.0, np.pi, N_CHORD)
    w = 0.5 * (1.0 - np.cos(beta))
    secs = [station(d, ay, x0(ay) + (x1(ay) - x0(ay)) * w, th, cb) for ay in ays]
    tris = []
    for (ua, la), (ub, lb) in zip(secs[:-1], secs[1:]):
        tris += _loft(ua, ub)                       # upper surface, outboard
        tris += _loft(lb, la)                       # lower surface
        if close_front:                             # face at x0, looking forward
            tris += [(ua[0], lb[0], la[0]), (ua[0], ub[0], lb[0])]
        if close_back:                              # face at x1, looking aft
            tris += [(ua[-1], lb[-1], ub[-1]), (ua[-1], la[-1], lb[-1])]
    tris += _cap(*secs[0])                          # inboard end
    tris += _cap(*secs[-1], flip=True)              # outboard end
    return tris


def _boom(d):
    """The right motor boom: a cylinder along x from the motor mount back
    into the wing at the motor's span station (the front end draws the motor
    and prop on its own)."""
    y = -d["motorY"]
    z = -d.get("motorZ", 0.0)
    x_front = -d["motorXAft"] - 0.004               # mount face, behind the motor body
    le = -section_geom(d, d["motorY"])[5]
    x_back = le - 0.01                              # 10 mm into the wing
    if x_front <= x_back:
        return []
    r = 0.5 * BOOM_D
    ang = np.linspace(0.0, 2 * np.pi, BOOM_SIDES + 1)
    ring = lambda x: [np.array([x, y + r * np.cos(a), z + r * np.sin(a)]) for a in ang]
    f, b = ring(x_front), ring(x_back)
    tris = []
    for i in range(BOOM_SIDES):
        tris += [(f[i], b[i], b[i + 1]), (f[i], b[i + 1], f[i + 1])]
        tris += [(np.array([x_front, y, z]), f[i + 1], f[i])]      # front cap
    return tris


def winglet_stations(d):
    """The config's winglet stations (sim/wing_config.py), as a dict of
    arrays, or None."""
    from sim import wing_config
    st = (d.get("winglet") or {}).get("stations", [])
    st = list(st.values()) if isinstance(st, dict) else list(st)
    if len(st) < 2:
        return None
    return {k: np.array([float(s_[k]) for s_ in st])
            for k in ("u", "y", "z", "le", "chord", "tc", "a1", "a2", "twistDeg")}


def winglet_us(d, step=0.002):
    """Where to put sections along the right winglet: each station, and
    evenly between them at most step apart (the tip, u = 0, is the wing's
    own).  Even spacing matters to the CAD's smooth loft: a long gap after
    short ones lets it overshoot into a hook."""
    u = winglet_stations(d)["u"]
    return np.concatenate([np.linspace(a, b, max(1, int(np.ceil((b - a) / step))) + 1)[1:]
                           for a, b in zip(u[:-1], u[1:])])


def winglet_station(d, u, xs, th, cb):
    """Upper and lower surface points (CAD frame) of the right winglet's
    section at u, for chord fractions xs: the wing's section, turned about
    body x to stand square to the curve (its "up" the curve's tangent turned
    a quarter turn up), twisted about its quarter chord."""
    w = winglet_stations(d)
    i = lambda k: float(np.interp(u, w["u"], w[k]))
    chord, le, y0, z0 = i("chord"), i("le"), i("y"), i("z")
    tc, a1, a2, twist = i("tc"), i("a1"), i("a2"), np.radians(i("twistDeg"))
    k = int(np.clip(np.searchsorted(w["u"], u, side="right") - 1, 0, len(w["u"]) - 2))
    ty, tz = w["y"][k + 1] - w["y"][k], w["z"][k + 1] - w["z"][k]
    n = np.hypot(ty, tz)
    up = np.array([-tz, ty]) / n
    zc = cb(xs, a1, a2)
    ht = 0.5 * th(xs, tc)
    out = []
    for z in (zc + ht, zc - ht):
        xa, za = xs - 0.25, z
        xr = xa * np.cos(twist) + za * np.sin(twist)
        zr = -xa * np.sin(twist) + za * np.cos(twist)
        aft = le + (0.25 + xr) * chord
        out.append(np.stack([-aft, -(y0 + up[0] * zr * chord), z0 + up[1] * zr * chord], 1))
    return out[0], out[1]


def _winglet(d, th, cb):
    """The right winglet's surface, lofted on from the tip section, capped at
    its own tip; None without one."""
    if winglet_stations(d) is None:
        return None
    beta = np.linspace(0.0, np.pi, N_CHORD)
    xs = 0.5 * (1.0 - np.cos(beta))
    secs = [station(d, 0.5 * d["span"], xs, th, cb)]
    secs += [winglet_station(d, u, xs, th, cb) for u in winglet_us(d)]
    tris = []
    for (ua, la), (ub, lb) in zip(secs[:-1], secs[1:]):
        tris += _loft(ua, ub) + _loft(lb, la)
    return tris + _cap(*secs[-1], flip=True)


def build(d):
    """(body triangles, elevon triangles, hinge dict) for a wing config."""
    th, cb = _section_fns()
    semi = 0.5 * d["span"]
    e_in, e_out, xh = d["elevonInboardY"], d["elevonOutboardY"], d["xHinge"]
    rhw = d["rootHalfWidth"]
    kinks = [rhw + d["break"]["t"] * (semi - rhw)] if "break" in d else []
    kinks += [rhw]                  # the centre strip's edge, where taper starts
    ays = np.unique(np.concatenate([np.linspace(0.0, semi, N_SPAN), [e_in, e_out], kinks]))
    inner = ays[ays <= e_in + 1e-12]
    flap = ays[(ays >= e_in - 1e-12) & (ays <= e_out + 1e-12)]
    outer = ays[ays >= e_out - 1e-12]

    # The hinge is the straight line the physics hinges on: swept at
    # hingeSweepDeg, through the mean hinge chord fraction xHinge at the
    # middle of the elevon -- so its chord fraction varies along the span.
    chord = lambda ay: section_geom(d, ay)[0]
    le = lambda ay: section_geom(d, ay)[5]
    if "break" in d:
        # a hinge is straight: through xHinge of the chord at the elevon's
        # two ends (the physics sweeps it panel by panel)
        h0, h1 = le(e_in) + xh * chord(e_in), le(e_out) + xh * chord(e_out)
        hinge_aft = lambda ay: h0 + (h1 - h0) * (ay - e_in) / max(e_out - e_in, 1e-9)
    else:
        mid = 0.5 * (e_in + e_out)
        tan_h = np.tan(np.radians(d.get("hingeSweepDeg", d["leSweepDeg"])))
        hinge_aft = lambda ay: le(mid) + xh * chord(mid) + tan_h * (ay - mid)
    xh_at = lambda ay: float(np.clip((hinge_aft(ay) - le(ay)) / chord(ay), 0.05, 0.98))
    zero, one = (lambda ay: 0.0), (lambda ay: 1.0)

    body = []
    if len(inner) > 1:
        body += _panel(d, inner, zero, one, th, cb)
    body += _panel(d, flap, zero, xh_at, th, cb, close_back=True)
    if len(outer) > 1:
        body += _panel(d, outer, zero, one, th, cb)
    elevon = _panel(d, flap, xh_at, one, th, cb, close_front=True)
    body += _boom(d)
    # the winglet, on from the tip (whose own cap is left inside it)
    body += _winglet(d, th, cb) or []

    # hinge line ends on the camber line, in the aero frame (x forward from
    # the CG, y right, z down)
    def hinge_pt(ay):
        u, lo = station(d, ay, np.array([xh_at(ay)]), th, cb)
        c = 0.5 * (u[0] + lo[0])
        return np.array([d["cgX"] + c[0], -c[1], d.get("cgZ", 0.0) - c[2]])
    a, b = hinge_pt(e_in), hinge_pt(e_out)
    ax = (b - a) / np.linalg.norm(b - a)
    vec = lambda v: {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
    hinge = {"pointR": vec(a), "axisR": vec(ax),
             "pointL": vec([a[0], -a[1], a[2]]),
             "axisL": vec([-ax[0], ax[1], -ax[2]])}   # mirrored, still pointing right
    return body, elevon, hinge


def write_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"wing_mesh.py".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for p, q, r in tris:
            p, q, r = (np.asarray(v, float) for v in (p, q, r))
            n = np.cross(q - p, r - p)
            n = n / (np.linalg.norm(n) or 1.0)
            f.write(struct.pack("<12fH", *n, *p, *q, *r, 0))


def generate(d, out_dir):
    """Write the two meshes into out_dir; returns the hinge dict."""
    body, elevon, hinge = build(d)
    os.makedirs(out_dir, exist_ok=True)
    write_stl(os.path.join(out_dir, "body_right.stl"), body)
    write_stl(os.path.join(out_dir, "elevon_right.stl"), elevon)
    return hinge


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0]
    with open(src) as f:
        d = json.load(f)
    hinge = generate(d, out)
    print(f"wrote {out}/body_right.stl, elevon_right.stl")
    print("hinge:", json.dumps(hinge))


if __name__ == "__main__":
    main()
