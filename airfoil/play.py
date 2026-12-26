"""Interactive design explorer: every design variable on a slider, a live 3D
view of the wing with its hardware inside, and the model's metrics and
constraint violations against the design it was loaded from.

    uv run python -m airfoil.play [airfoil/fpv/lipo680_hq65_abs_v5.json] [--port 8050]

The 3D view follows the slider as it is dragged; the metrics follow when it is
let go.  The designs offered are the FPV cruiser's (airfoil/fpv), each with
the options it was made with, and the acro BASELINE.  The first look at a
combination of options compiles its model (about a minute; the 3D view only
needs a few seconds of it), and it is kept for the session.

"Save" writes what is on the sliders to airfoil/fpv/saved, in the same format
as the other design files, and adds it to the list.  What the constraints mean
is in airfoil.explain.
"""

import argparse
import copy
import datetime
import glob
import json
import os
import re
import threading
import traceback

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, callback, clientside_callback, ctx, dcc, html, no_update

import airfoil.airfoil_model as am
import airfoil.optimize as ao
from airfoil import explain, lateral
from airfoil import fpv_cruiser as fc
from sim import powertrain as pt
from sim.components import HORN_AXIS, SERVO_BOXES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = list(am.DESIGN_VARS)
ACRO = "acro baseline"
DEFAULT = "airfoil/fpv/lipo680_hq65_abs_v5.json"
SAVED = "airfoil/fpv/saved"
TOLERANCE = 1e-3                # a violation below this is met (fpv_cruiser.describe)

GROUPS = [
    ("Planform", ["span", "root_chord", "break_chord", "tip_chord", "break_frac", "root_width",
                  "break_le", "tip_le"]),
    ("Height, twist", ["break_z", "tip_z", "root_incidence_deg", "break_incidence_deg",
                       "tip_incidence_deg"]),
    ("Sections", ["root_thickness", "break_thickness", "tip_thickness", "camber_a1", "camber_a2",
                  "break_camber_a1", "break_camber_a2", "tip_camber_a1", "tip_camber_a2"]),
    ("Elevon, motors", ["x_hinge", "x_hinge_out", "elevon_inboard_frac", "motor_frac", "motor_dz"]),
    ("Hardware", ["battery_station", "fc_station", "vtx_station", "servo_chord_frac",
                  "servo_span_frac"]),
    ("Linkage", ["servo_height", "servo_rod_dy", "servo_travel_mm", "flap_x_mm", "flap_y_mm"]),
    ("Winglets", list(am.WINGLET_VARS)),
]
_listed = [n for _, names in GROUPS for n in names]
GROUPS.append(("Other", [n for n in NAMES if n not in _listed]))    # a variable added since
# what the servos-on-the-hinge layout ignores: it derives them from the hinge
# and elevon, and has no linkage
DIRECT_DRIVE_INERT = set(GROUPS[5][1]) | {"servo_chord_frac", "servo_span_frac"}

# The servo's stroke is pinned in the optimizer's box; here it is free to try.
RANGES = dict(ao.BOUNDS, servo_travel_mm=(5.0, 13.0))


# --- Models, one per combination of options ------------------------------------
#
# The options are module constants of airfoil_model and sim.powertrain, read
# when a function is traced.  So: put them back to what they were on import,
# set the options, drop everything JAX has traced under others, and compile
# ahead of time -- a compiled function keeps the constants it was traced with.

def _constants(module):
    return {k: copy.deepcopy(v) for k, v in vars(module).items()
            if k.isupper() and not k.startswith("_") and not callable(v)}


ACRO_DIRECT_DRIVE = am.DIRECT_DRIVE
_PRISTINE = [(m, _constants(m)) for m in (am, pt, fc)]


def _apply(config):
    for module, values in _PRISTINE:
        for k, v in values.items():
            setattr(module, k, copy.deepcopy(v))
    if config is not None:
        config = dict(config)
        max_sweep, friction = config.pop("max_sweep", None), config.pop("friction", None)
        fc.configure(**config)
        am.MAX_OUTER_C4_SWEEP_DEG = max_sweep
        if friction is not None:
            am.CD0_FRICTION_SHARE = friction
    jax.clear_caches()


N_CHORD = 18                    # points per surface, cosine-spaced
N_BAND = (9, 13, 4)             # span stations inboard of, along, outboard of the elevon


def _band(a, b, n, kinks):
    """n even stations from a to b, and the kinks between them (one outside
    lands on an end: a panel of no width, which draws as nothing)."""
    return jnp.sort(jnp.concatenate([a + (b - a) * jnp.linspace(0.0, 1.0, n),
                                     jnp.clip(kinks, jnp.minimum(a, b), jnp.maximum(a, b))]))


def _surface(xs, chord, tc, a1, a2, twist, le, y0, z0, up_y, up_z):
    """The closed ring of a section, upper surface from the front then lower
    back to it, as sim.wing_mesh.station and winglet_station place it: (n, 3)
    m, x forward from the root LE, y out on the right wing, z up."""
    zc, ht = am.camber_line(xs, a1, a2), 0.5 * am.thickness_at(xs, tc)
    x, z = jnp.concatenate([xs, xs[::-1]]), jnp.concatenate([zc + ht, (zc - ht)[::-1]])
    xa = x - 0.25
    xr = xa * jnp.cos(twist) + z * jnp.sin(twist)
    zr = -xa * jnp.sin(twist) + z * jnp.cos(twist)
    return jnp.stack([-(le + (0.25 + xr) * chord), y0 + up_y * zr * chord,
                      z0 + up_z * zr * chord], -1)


def geometry(p):
    """The right half's lofted surfaces and the hardware's places, for the 3D
    view.  Traceable, and always the same shapes."""
    g = am.unpack(p)
    pf = am.planform_of(g)
    semi = 0.5 * g["span"]
    e_in = jnp.minimum(g["elevon_inboard_y"], g["elevon_outboard_y"])
    e_out = g["elevon_outboard_y"]
    at = lambda y: am.pf_at(pf, y / semi)
    s0, s1 = at(e_in), at(e_out)
    h0, h1 = s0.le + g["x_hinge"] * s0.chord, s1.le + g["x_hinge_out"] * s1.chord
    w = 0.5 * (1.0 - jnp.cos(jnp.linspace(0.0, jnp.pi, N_CHORD)))

    def hinge(y):
        s = at(y)
        aft = h0 + (h1 - h0) * (y - e_in) / jnp.maximum(e_out - e_in, 1e-9)
        return jnp.clip((aft - s.le) / s.chord, 0.05, 0.98)

    def panel(ys, x0, x1):
        def ring(y):
            s, a, b = at(y), x0(y), x1(y)
            return _surface(a + (b - a) * w, s.chord, s.thick / s.chord, s.a1, s.a2,
                            jnp.radians(s.inc), s.le, y, s.z, 0.0, 1.0)
        return jax.vmap(ring)(ys)

    kinks = pf.f[1:3] * semi
    nose, tail = (lambda y: 0.0 * y), (lambda y: 0.0 * y + 1.0)
    flap = _band(e_in, e_out, N_BAND[1], kinks)
    out = {"wing": [panel(_band(0.0, e_in, N_BAND[0], kinks), nose, tail),
                    panel(flap, nose, hinge),
                    panel(_band(e_out, semi, N_BAND[2], kinks), nose, tail)],
           "elevon": panel(flap, hinge, tail)}
    if pf.wl is not None:
        st = am.winglet_stations(pf)
        ty, tz = jnp.diff(st["y"]), jnp.diff(st["z"])
        n = jnp.hypot(ty, tz)
        # each station squared to the piece of the curve before it (the tip:
        # the wing's own section)
        up_y = jnp.concatenate([jnp.zeros(1), -tz / n])
        up_z = jnp.concatenate([jnp.ones(1), ty / n])
        out["wing"].append(jax.vmap(
            lambda c, tc, a1, a2, tw, le, y, z, uy, uz: _surface(
                w, c, tc, a1, a2, jnp.radians(tw), le, y, z, uy, uz))(
            st["chord"], st["tc"], st["a1"], st["a2"], st["twist_deg"], st["le"],
            st["y"], st["z"], up_y, up_z))
    out["layout"] = am.hardware_layout(p, f=lambda v: jnp.asarray(v, float))
    out["servo_axes"], out["servo_origin"] = servo_place(g, pf, out["layout"]["servo"])
    x_le, _ = am.pf_le_point(pf, g["motor_y"] / semi)
    r = am.evaluate(p)          # traced whole, but only what these need is compiled
    out["cg"], out["ac"] = (r["cg_station"], r["cg_height"]), r["ac_station"]
    out["prop_x"], out["boom_x"] = -(x_le - g["motor_standoff"]), -(x_le + 0.010)
    return out


def servo_place(g, pf, layout):
    """(axes, origin) of the right servo's own frame (sim.components
    SERVO_BOXES: its output face at y 0) in the 3D view's, as sim.wing_cad
    places it: on the hinge with its output axis on the hinge line, or ahead
    of it with its body's middle at the layout's station.  Either way it is
    square to the hinge, its output outboard, along its section's chord."""
    if am.DIRECT_DRIVE:
        o, ax, n, slope = am.direct_drive_frame(g, pf)
        x_dir = -jnp.stack([n[0], n[1], slope])                 # its long side ahead
        x_dir = x_dir / jnp.linalg.norm(x_dir)
        origin = o - 1e-3 * HORN_AXIS[0] * x_dir
    else:
        y = jnp.stack([g["elevon_inboard_y"], g["elevon_outboard_y"]])
        dx, dy = jnp.diff(am.hinge_line_at(g, pf, y)[0])[0], y[1] - y[0]
        ax = jnp.stack([dx, dy, 0.0]) / jnp.hypot(dx, dy)
        x_dir = jnp.stack([ax[1], -ax[0], -jnp.tan(jnp.radians(layout["pitchDeg"]))])
        x_dir = x_dir / jnp.linalg.norm(x_dir)
        mid = 0.5e-3 * sum(SERVO_BOXES["body"][0]) * x_dir - 0.5 * am.SERVO_WIDTH * ax
        origin = jnp.stack([layout["x"], layout["y"],
                            layout["zFloor"] + 0.5 * am.SERVO_DEPTH]) - mid
    fwd = jnp.array([-1.0, 1.0, 1.0])                           # x aft -> x forward
    x_dir, ax = x_dir * fwd, ax * fwd
    return jnp.stack([x_dir, ax, jnp.cross(x_dir, ax)], 1), origin * fwd


def metrics(p, cruiser):
    """Everything the metrics panel shows, traced as one function."""
    r = am.evaluate(p)
    lat = am.lateral_evaluate(p, r)
    c = dict(am.constraints(p, _r=r, _lat=lat))
    out = {"mass": r["mass"] * 1e3, "twr": r["twr"], "v_stall": r["v_stall"],
           "static_margin": 100.0 * r["static_margin"], "area": r["area"] * 1e4,
           "aspect_ratio": r["aspect_ratio"], "cg": 1e3 * r["cg_station"], "ac": 1e3 * r["ac_station"]}
    if cruiser:
        t = fc.speed_terms(am, p, r)
        c.update(t["violations"])
        out.update({k: t[k] for k in ("minutes", "v_cruise", "endurance_min", "range_km")})
    else:
        out.update({k: lat[k] for k in ("env_pitch_mass", "env_lat_mass")})
    out["violations"] = c
    return out


class Model:
    """The compiled functions of one set of options, and its hardware's sizes."""

    def __init__(self, config):
        self.cruiser = config is not None
        _apply(config)
        p = jnp.asarray(am.BASELINE, float)
        self._geometry = jax.jit(geometry).lower(p).compile()
        self.size = {k: getattr(am, k) for k in (
            "BATTERY_LENGTH", "BATTERY_WIDTH", "BATTERY_THICKNESS", "VTX_MASS", "VTX_SIZE",
            "CAMERA_LENGTH", "CAMERA_SIZE", "CAMERA_PIVOT", "FC_ARM_SPAN", "FC_ARM_WIDTH",
            "FC_HEIGHT", "SERVO_DEPTH", "PROP_DIAMETER", "BOOM_DIAMETER",
            "MOTOR_BELL_DIAMETER", "DIRECT_DRIVE")}
        self.limits = explain.limits(am, lateral, fc)
        self._metrics = None
        self._config = config

    def compile_metrics(self):
        _apply(self._config)
        f = jax.jit(lambda p: metrics(p, self.cruiser))
        self._metrics = f.lower(jnp.asarray(am.BASELINE, float)).compile()

    def geometry(self, x):
        return jax.tree.map(np.asarray, self._geometry(jnp.asarray(x, float)))

    def metrics(self, x):
        return jax.tree.map(float, self._metrics(jnp.asarray(x, float)))


_MODELS = {}
_BUILDING = threading.Lock()        # the module constants are shared: one at a time


def model(config, with_metrics=False):
    key = json.dumps(config, sort_keys=True)
    m = _MODELS.get(key)
    if m is None or (with_metrics and m._metrics is None):
        with _BUILDING:
            m = _MODELS.get(key)
            if m is None:
                m = _MODELS[key] = Model(config)
            if with_metrics and m._metrics is None:
                m.compile_metrics()
    return m


# --- Designs -------------------------------------------------------------------

def load(path):
    """(design vector, configure()'s options or None) of a design file."""
    if path == ACRO:
        return np.asarray(am.BASELINE, float), None
    with open(os.path.join(ROOT, path)) as f:
        doc = json.load(f)
    x = am.design_vector(dict(zip(doc["design_vars"], doc["points"][0]["x"])))
    config = None if doc.get("acro") else dict(doc.get("config") or {"battery": "lipo680"})
    return np.asarray(x, float), config


def design_files():
    out = []
    for path in (sorted(glob.glob(os.path.join(ROOT, "airfoil/fpv/*.json")))
                 + sorted(glob.glob(os.path.join(ROOT, SAVED, "*.json")))):
        with open(path) as f:
            doc = json.load(f)
        if "design_vars" in doc and doc.get("points"):
            out.append(os.path.relpath(path, ROOT))
    return out


def design_options(files):
    name = lambda f: os.path.basename(f).removesuffix(".json")
    return [{"label": ("saved: " if f.startswith(SAVED + "/") else "") + name(f), "value": f}
            for f in files + [ACRO]]


def note_of(path):
    if path == ACRO:
        return "The acro wing the model started from."
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f).get("note", "")


def unrounded(x, x0):
    """The sliders' values, with the ones left alone put back to the loaded
    design's own (the sliders show six figures)."""
    same = np.array([float(f"{b:.6g}") == a for a, b in zip(x, x0)])
    return np.where(same, x0, x)


def save_design(name, note, x, config, q, base):
    """Write a design as airfoil/fpv's files are, never over another; its path.
    ``q``: its metrics; ``base``: the design it was made from."""
    name = re.sub(r"\s+", "_", (name or "").strip()).removesuffix(".json")
    if not re.fullmatch(r"\w[\w.+-]*", name):
        raise ValueError("Give it a name made of letters, digits, spaces and . _ + -")
    path = f"{SAVED}/{name}.json"
    violations = {k: v for k, v in q["violations"].items() if not v <= TOLERANCE}
    point = {"x": [float(v) for v in x],
             **{k: v for k, v in q.items() if k != "violations"}, "violations": violations}
    doc = {"note": (note or "").strip(), "made_from": base,
           "saved": datetime.datetime.now().isoformat(timespec="seconds"),
           **({"acro": True} if config is None else {"config": config}),
           "design_vars": NAMES, "points": [point]}
    os.makedirs(os.path.join(ROOT, SAVED), exist_ok=True)
    body = json.dumps(doc, indent=1)
    try:
        with open(os.path.join(ROOT, path), "x") as f:
            f.write(body)
    except FileExistsError:
        raise ValueError(f"There is already a saved design called {name}: pick another name") from None
    return path


def with_options(config, options):
    """The loaded design's config with the two switches as set."""
    if config is None:
        return None
    config = dict(config, direct_drive="direct" in options)
    config.pop("cell_across", None)
    if "across" in options:
        config["cell_across"] = True
    return config


def switches(config):
    """The two switches; the acro baseline's are fixed as it is modelled."""
    return [{"label": label, "value": value, "disabled": config is None} for label, value in (
        (" battery across the span", "across"), (" servos on the hinge (no linkage)", "direct"))]


def options_of(config):
    if config is None:
        return ["direct"] if ACRO_DIRECT_DRIVE else []
    return ([o for o, k in (("across", "cell_across"), ("direct", "direct_drive")) if config.get(k)])


# --- The 3D view ---------------------------------------------------------------

def _loft(rings):
    """(vertices, triangles) of a loft through closed rings, both ends capped."""
    m, n = rings.shape[:2]
    a = (np.arange(m - 1)[:, None] * n + np.arange(n)[None]).ravel()
    b = (np.arange(m - 1)[:, None] * n + (np.arange(n)[None] + 1) % n).ravel()
    tris = [np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)]
    half = n // 2
    k = np.arange(half - 1)         # across a ring: upper point k to lower point k
    for base in (0, (m - 1) * n):
        u0, u1, l0, l1 = base + k, base + k + 1, base + n - 1 - k, base + n - 2 - k
        tris += [np.stack([u0, u1, l1], 1), np.stack([u0, l1, l0], 1)]
    return rings.reshape(-1, 3), np.concatenate(tris)


def _join(parts):
    v, t, n = [], [], 0
    for pv, pt_ in parts:
        v.append(pv)
        t.append(pt_ + n)
        n += len(pv)
    return np.concatenate(v), np.concatenate(t)


def _both(parts):
    """Right-half parts (y out) as both sides, y to the left."""
    v, t = _join(parts)
    return _join([(v * [1, -1, 1], t), (v, t[:, ::-1])])


def _box(x0, x1, y0, y1, z0, z1, pitch_deg=0.0):
    """A box pitched nose-up about its middle, its bottom face's middle at z0."""
    v = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    xm, a = 0.5 * (x0 + x1), np.radians(pitch_deg)
    dx, dz = v[:, 0] - xm, v[:, 2] - z0
    v[:, 0], v[:, 2] = xm + dx * np.cos(a) - dz * np.sin(a), z0 + dx * np.sin(a) + dz * np.cos(a)
    t = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
                  (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    return v, t


def _turned_box(x, y, z, R, origin):
    """The box x by y by z (pairs) of a part's own frame, whose axes are the
    columns of ``R`` and whose origin is at ``origin``."""
    v, t = _box(*x, *y, *z)
    return v @ R.T + origin, t


def _cylinder(x0, x1, y, z, radius, n=24):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    half = lambda x, s: np.stack([np.full(n // 2, x), y + radius * np.cos(a[:n // 2]),
                                  z + s * radius * np.sin(a[:n // 2])], 1)
    ring = lambda x: np.concatenate([half(x, 1.0), half(x, -1.0)[::-1]])
    return _loft(np.stack([ring(x0), ring(x1)]))


def _mesh(name, parts, color, opacity=1.0, flat=True):
    v, t = _join(parts)
    v = (v * 1e3).astype(np.float32)
    t = t.astype(np.int32)
    return go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=t[:, 0], j=t[:, 1], k=t[:, 2],
                     name=name, color=color, opacity=opacity, showlegend=True, flatshading=flat,
                     hoverinfo="name", lighting=dict(ambient=0.55, diffuse=0.7, specular=0.1))


def _line(name, aft, z, color, dash):
    """A line across the centre section at a station, m aft of the root LE."""
    return go.Scatter3d(x=[-1e3 * aft] * 2, y=[-60.0, 60.0], z=[1e3 * z] * 2, mode="lines",
                        name=name, hoverinfo="name", line=dict(color=color, width=6, dash=dash))


VIEWS = {
    "Perspective": dict(eye=dict(x=1.1, y=-0.9, z=0.8), up=dict(x=0, y=0, z=1)),
    "Top": dict(eye=dict(x=0, y=0, z=1.8), up=dict(x=1, y=0, z=0)),
    "Bottom": dict(eye=dict(x=0, y=0, z=-1.8), up=dict(x=1, y=0, z=0)),
    "Front": dict(eye=dict(x=1.8, y=0, z=0), up=dict(x=0, y=0, z=1)),
    "Side": dict(eye=dict(x=0, y=-1.8, z=0), up=dict(x=0, y=0, z=1)),
}


def view_3d(m, x, solid=False, camera=None, revision=0):
    """The figure, seen from ``camera`` (a plotly camera; VIEWS' first if
    None).  A new ``revision`` drops any turning by hand since the last."""
    q, s = m.geometry(x), m.size
    lay = q["layout"]
    f = lambda v: float(v)
    skin = 1.0 if solid else 0.35
    traces = []
    mo = lay["motor"]
    y, z, r = f(mo["y"]), f(mo["z"]), 0.5 * s["PROP_DIAMETER"]
    px = f(q["prop_x"])
    traces += [
        _mesh("motor booms", [_both([
            _cylinder(f(q["boom_x"]), -f(mo["mountX"]), y, z, 0.5 * s["BOOM_DIAMETER"])])],
            "#5D6D75", skin),
        _mesh("motors", [_both([
            _cylinder(-f(mo["mountX"]), px, y, z, 0.5 * s["MOTOR_BELL_DIAMETER"])])], "#2C3E50"),
        _mesh("props", [_both([_cylinder(px - 0.0005, px + 0.0005, y, z, r, 48)])], "#2E86C1", 0.25),
    ]
    b, w = lay["battery"], 0.5 * s["BATTERY_WIDTH"]
    traces.append(_mesh("battery", [_box(-f(b["x1"]), -f(b["x0"]), -w, w, f(b["zFloor"]),
                                         f(b["zFloor"]) + s["BATTERY_THICKNESS"], f(b["pitchDeg"]))],
                        "#F5B041"))
    # the board and the plate it hangs from, a plus of arms along the root's chord
    c, h, w = lay["fc"], 0.5 * s["FC_ARM_SPAN"], 0.5 * s["FC_ARM_WIDTH"]
    a, tall = np.radians(f(c["pitchDeg"])), (0.0, s["FC_HEIGHT"])
    R = np.array([[np.cos(a), 0.0, -np.sin(a)], [0.0, 1.0, 0.0], [np.sin(a), 0.0, np.cos(a)]])
    at = np.array([-f(c["x"]), 0.0, f(c["zFloor"])])
    traces.append(_mesh("flight controller", [_turned_box((-h, h), (-w, w), tall, R, at),
                                              _turned_box((-w, w), (-h, h), tall, R, at)], "#27AE60"))
    if "vtx" in lay:
        v, w = lay["vtx"], 0.5 * s["VTX_SIZE"][1]
        traces.append(_mesh("video transmitter", [
            _box(-f(v["x1"]), -f(v["x0"]), -w, w, f(v["zFloor"]), f(v["zFloor"]) + s["VTX_SIZE"][2],
                 f(v["pitchDeg"]))], "#8E44AD"))
    if "camera" in lay:
        k = lay["camera"]
        face, zc = -f(k["faceX"]), f(k["pivot"][1])
        w, t = 0.5 * s["CAMERA_SIZE"][0], 0.5 * s["CAMERA_SIZE"][1]
        traces.append(_mesh("camera", [_box(face - s["CAMERA_LENGTH"], face, -w, w, zc - t, zc + t)],
                            "#C0392B"))
    R, at = q["servo_axes"].astype(float), q["servo_origin"].astype(float)
    hd = 1e3 * 0.5 * s["SERVO_DEPTH"]
    traces.append(_mesh("servos", [_both([
        _turned_box(xs, ys, (-0.5 * hd, 0.5 * hd) if part == "slider" else (-hd, hd), 1e-3 * R, at)
        for part, (xs, ys) in SERVO_BOXES.items()])], "#16A085"))
    # see-through surfaces last, over what is inside them
    traces += [
        _mesh("elevons", [_both([_loft(q["elevon"])])], "#E8743B", skin, flat=False),
        _mesh("skin", [_both([_loft(r) for r in q["wing"]])], "#C9D1D6", skin, flat=False),
    ]
    traces += [_line(name, f(xa), f(q["cg"][1]), color, dash) for name, xa, color, dash in (
        ("centre of gravity", q["cg"][0], "#D50000", "solid"),
        ("aerodynamic centre", q["ac"], "#2962FF", "dash"))]
    # a fixed frame, so that a wing drawn smaller is one that got smaller; it
    # gives only for a wing that would not fit in it
    pts = np.array([[lim(t[k]) for lim in (np.min, np.max)] for t in traces for k in "xyz"])
    pts = pts.reshape(-1, 3, 2)
    lo = np.minimum(pts[:, :, 0].min(0) - 5.0, [-250.0, -240.0, -75.0])
    hi = np.maximum(pts[:, :, 1].max(0) + 5.0, [50.0, 240.0, 75.0])
    size = (hi - lo) / 240.0
    fig = go.Figure(traces)
    axis = lambda i, title: dict(showbackground=False, color="#90A4AE", title=title,
                                 range=[float(lo[i]), float(hi[i])])
    fig.update_layout(
        uirevision="keep", margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white",
        legend=dict(x=0.0, y=1.0, bgcolor="rgba(255,255,255,0.6)", itemsizing="constant"),
        scene=dict(uirevision=revision,
                   camera=dict(camera or VIEWS["Perspective"], projection=dict(type="orthographic")),
                   aspectmode="manual",
                   aspectratio=dict(x=float(size[0]), y=float(size[1]), z=float(size[2])),
                   xaxis=axis(0, "forward, mm"), yaxis=axis(1, "left, mm"),
                   zaxis=axis(2, "up, mm")))
    return fig


# --- The page ------------------------------------------------------------------

ROWS = [        # key, label, unit, format, better: up, down or neither
    ("minutes", "10 km time", "min", ".2f", -1), ("v_cruise", "10 km speed", "m/s", ".2f", 1),
    ("range_km", "Range", "km", ".2f", 1), ("endurance_min", "Endurance", "min", ".1f", 1),
    ("env_pitch_mass", "Pitch envelope", "", ".3f", 0), ("env_lat_mass", "Lateral envelope", "", ".3f", 0),
    ("mass", "Mass", "g", ".1f", -1), ("twr", "Thrust to weight", "", ".2f", 1),
    ("v_stall", "Stall speed", "m/s", ".2f", -1), ("static_margin", "Static margin", "%", ".1f", 0),
    ("cg", "CG aft of the nose", "mm", ".1f", 0), ("ac", "Aero centre aft", "mm", ".1f", 0),
    ("area", "Wing area", "cm\u00b2", ".0f", 0), ("aspect_ratio", "Aspect ratio", "", ".2f", 0),
]


def metrics_view(now, ref, limits):
    """The metrics against the loaded design's, and what is violated."""
    # no speed covers 10 km: speed_terms then reports the time at the slowest tried
    flies = lambda q: q.get("v_cruise", 1.0) > 0.0
    text = lambda q, k, fmt: ("none" if k in ("minutes", "v_cruise") and not flies(q)
                              else format(q[k], fmt))
    cell = {"padding": "3px 8px", "textAlign": "right", "whiteSpace": "nowrap"}
    head = html.Tr([html.Th(t, style=dict(cell, color="#607D8B", fontWeight="normal"))
                    for t in ("", "now", "loaded", "change")])
    rows = []
    for k, label, unit, fmt, better in ROWS:
        if k not in now:
            continue
        change, color = "", "#263238"
        if text(now, k, fmt) != text(ref, k, fmt) and "none" not in (text(now, k, fmt), text(ref, k, fmt)):
            d = now[k] - ref[k]
            change = format(d, "+" + fmt)
            color = {True: "#1E8449", False: "#C0392B"}[d * better > 0] if better else color
        rows.append(html.Tr([
            html.Td(f"{label}{', ' + unit if unit else ''}", style=dict(cell, textAlign="left")),
            html.Td(text(now, k, fmt), style=dict(cell, fontWeight="bold")),
            html.Td(text(ref, k, fmt), style=cell),
            html.Td(change, style=dict(cell, color=color))]))
    bad = {k: v for k, v in now["violations"].items() if not v <= TOLERANCE}       # nan too
    was = {k: v for k, v in ref["violations"].items() if not v <= TOLERANCE}
    if bad:
        verdict = html.Div(f"{len(bad)} constraint{'s' * (len(bad) > 1)} violated",
                           style={"color": "#C0392B", "fontWeight": "bold"})
    else:
        verdict = html.Div("Feasible: every constraint met",
                           style={"color": "#1E8449", "fontWeight": "bold"})
    grey = {"color": "#607D8B"}
    broken = [html.Div([
        html.Div([html.B(explain.title(k)), html.Span(f"  {k}", style=dict(grey, fontSize="11px"))]),
        html.Div(explain.amount(k, v, limits) + ("  (loaded design too)" if k in was else ""),
                 style={"color": "#C0392B"}),
        html.Div(explain.text(k, limits), style=dict(grey, lineHeight="1.35")),
    ], style={"margin": "8px 0", "paddingLeft": "8px", "borderLeft": "3px solid #C0392B"})
        for k, v in sorted(bad.items(), key=lambda kv: -kv[1])]
    # everything that is checked, to look up (SCRIPT keeps what is opened open)
    keys = list(now["violations"])
    groups = [g for g in (*explain.GROUPS, "Other") if any(explain.group(k) == g for k in keys)]
    every = html.Details([
        html.Summary(f"All {len(keys)} constraints explained",
                     style={"cursor": "pointer", "fontWeight": "bold"}),
        *[html.Div([html.Div(g, style=dict(grey, margin="8px 0 2px"))] + [
            html.Details([
                html.Summary([html.Span("\u2717 " if k in bad else "\u2713 ",
                                        style={"color": "#C0392B" if k in bad else "#1E8449"}),
                              explain.title(k)], style={"cursor": "pointer"}),
                html.Div([explain.text(k, limits), html.Div(k, style={"fontSize": "11px"})],
                         style=dict(grey, padding="2px 0 6px 16px", lineHeight="1.35"))],
                id=f"why-{k}")
            for k in keys if explain.group(k) == g]) for g in groups]],
        id="why-all", style={"marginTop": "12px"})
    return html.Div([html.Table([head] + rows, style={"borderCollapse": "collapse"}),
                     html.Div([verdict, html.Div(broken), every], style={"padding": "8px"})])


def slider(name, value, inert):
    lo, hi = RANGES[name]
    value = float(f"{value:.6g}")
    lo, hi = min(lo, value), max(hi, value)     # a loaded design may sit outside the box
    return html.Div([
        html.Label(name + ("  (unused: servos on the hinge)" if inert else ""),
                   style={"fontSize": "12px", "color": "#90A4AE" if inert else "#263238"}),
        dcc.Slider(id={"type": "var", "name": name}, min=lo, max=hi, step=10.0 ** np.floor(np.log10((hi - lo) / 200.0)),
                   value=value, marks=None, updatemode="mouseup"),
    ], style={"padding": "2px 6px"})


def sliders(x, config, open_groups=("Planform",)):
    v = dict(zip(NAMES, (float(a) for a in x)))
    direct = "direct" in options_of(config)
    return [html.Details([
        html.Summary(f"{title} ({len(names)})", style={"cursor": "pointer", "fontWeight": "bold",
                                                      "padding": "6px"}),
        *[slider(n, v[n], direct and n in DIRECT_DRIVE_INERT) for n in names],
    ], open=title in open_groups) for title, names in GROUPS if names]


CSS = """
body { margin: 0 }
.dash-slider-container { gap: 6px }
.dash-input-container.dash-range-slider-input, input.dash-range-slider-input {
  width: 84px !important; min-width: 84px !important; font-size: 12px }
"""


# Enter applies a typed value, as leaving the box does; and the explanations
# opened stay open when the metrics are drawn again (Dash builds them anew).
SCRIPT = """
addEventListener("keydown", e => {
  if (e.key === "Enter" && e.target.matches("#sliders input")) e.target.blur() });
const opened = new Set();
addEventListener("toggle", e => {
  if (e.target.id.startsWith("why-") && e.target.isConnected)
    opened[e.target.open ? "add" : "delete"](e.target.id) }, true);
new MutationObserver(() => opened.forEach(id => {
  const d = document.getElementById(id);
  if (d && !d.open && !d.dataset.seen) d.open = true;
  if (d) d.dataset.seen = 1 })).observe(document, {childList: true, subtree: true});
"""


def make_app(start):
    app = Dash(__name__, title="Wing design explorer")
    app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style><script>{SCRIPT}</script></head>")
    app.layout = lambda: page(start)        # on each visit: designs saved since are listed
    return app


def page(start):
    files = design_files()
    if start not in files + [ACRO]:
        files.insert(0, start)
    x, config = load(start)
    wide = {"width": "100%", "boxSizing": "border-box", "marginBottom": "4px"}
    return html.Div([
        dcc.Store(id="view", data=["Perspective", 0]),      # the button last pressed, and a count
        dcc.Store(id="turned"),                             # [count, the camera turned by hand since]
        html.Div([
            html.Div([
                html.H3("Wing design explorer", style={"margin": "4px 6px"}),
                dcc.Dropdown(id="design", clearable=False, value=start,
                             options=design_options(files)),
                html.Div(note_of(start), id="note", style={
                    "fontSize": "12px", "color": "#607D8B", "margin": "4px 6px", "maxHeight": "64px",
                    "overflowY": "auto"}),
                html.Button("Reset to this design", id="reset", style={"margin": "6px"}),
                dcc.Checklist(id="options", value=options_of(config), options=switches(config),
                    style={"padding": "0 6px 6px", "fontSize": "13px"}),
                html.Details([
                    html.Summary("Save this design", style={"cursor": "pointer", "fontWeight": "bold",
                                                            "padding": "2px 0 6px"}),
                    dcc.Input(id="save-name", placeholder="name", maxLength=80, style=wide),
                    dcc.Textarea(id="save-note", placeholder="notes (optional)",
                                 style=dict(wide, height="48px")),
                    html.Button("Save", id="save"),
                ], open=True, style={"padding": "0 6px 6px", "fontSize": "13px"}),
                dcc.Loading(html.Div(id="saved", style={"fontSize": "12px", "padding": "0 6px 6px"}),
                            type="dot"),
                html.Div(sliders(x, config), id="sliders"),
            ], style={"width": "330px", "flex": "none", "height": "100vh", "overflowY": "auto",
                      "borderRight": "1px solid #CFD8DC"}),
            html.Div([
                html.Div([html.Button(v, id={"type": "view", "name": v}, style={"marginRight": "4px"})
                          for v in VIEWS]
                         + [dcc.Checklist(id="solid", value=[], options=[
                             {"label": " solid skin", "value": "solid"}],
                             style={"display": "inline-block", "marginLeft": "10px"})],
                         style={"padding": "8px"}),
                dcc.Graph(id="wing", style={"flex": "1", "minHeight": 0},
                          config={"displaylogo": False, "scrollZoom": True}),
            ], style={"flex": "1", "minWidth": 0, "display": "flex", "flexDirection": "column"}),
            html.Div([
                html.Div(id="status", style={"padding": "8px", "minHeight": "18px", "color": "#607D8B"}),
                html.Div(id="metrics", style={"fontSize": "13px"}),
            ], style={"width": "340px", "flex": "none", "height": "100vh", "overflowY": "auto",
                      "borderLeft": "1px solid #CFD8DC"}),
        ], style={"display": "flex", "height": "100vh"}),
    ], style={"fontFamily": "system-ui, sans-serif"})


@callback(Output("sliders", "children"), Output("options", "value"),
          Output("options", "options"), Output("note", "children"), Input("design", "value"), Input("reset", "n_clicks"), prevent_initial_call=True)
def load_design(path, _):
    x, config = load(path)
    return sliders(x, config), options_of(config), switches(config), note_of(path)


@callback(Output("saved", "children"), Output("design", "options"), Input("save", "n_clicks"),
          State("save-name", "value"), State("save-note", "value"), State({"type": "var", "name": ALL}, "value"),
          State({"type": "var", "name": ALL}, "id"), State("options", "value"), State("design", "value"),
          prevent_initial_call=True)
def save(_, name, note, values, ids, options, base):
    say = lambda text, ok: html.Span(text, style={"color": "#1E8449" if ok else "#C0392B"})
    x = _vector(values, ids)
    if x is None:
        return say("A slider has no value: fill it in first", False), no_update
    x0, config = load(base)
    x, config = unrounded(x, x0), with_options(config, options)
    try:
        path = save_design(name, note, x, config, model(config, True).metrics(x), base)
    except ValueError as e:
        return say(str(e), False), no_update
    except Exception as e:
        traceback.print_exc()
        return say(f"Not saved: {e}", False), no_update
    files = design_files()
    return say(f"Saved to {path}. It is in the list above.", True), design_options(
        files if base in files + [ACRO] else [base] + files)


@callback(Output("view", "data"), Input({"type": "view", "name": ALL}, "n_clicks"),
          State("view", "data"), prevent_initial_call=True)
def turn(_, view):
    return [ctx.triggered_id["name"], view[1] + 1]


# Plotly's own memory of a hand-turned view (uirevision) loses it when the
# figure is replaced, so it is kept here and sent back with the next figure.
clientside_callback(
    """(moved, view) => moved && moved["scene.camera"] ? [view[1], moved["scene.camera"]]
                                                       : window.dash_clientside.no_update""",
    Output("turned", "data"), Input("wing", "relayoutData"), State("view", "data"),
    prevent_initial_call=True)


def _vector(values, ids):
    v = {i["name"]: a for i, a in zip(ids, values)}
    return None if any(v.get(n) is None for n in NAMES) else np.array([v[n] for n in NAMES], float)


VAR = {"type": "var", "name": ALL}


@callback(Output("wing", "figure"),
          Input(VAR, "drag_value"), Input(VAR, "value"), Input("options", "value"),
          Input("solid", "value"), Input("view", "data"), State("turned", "data"), State(VAR, "id"),
          State("design", "value"))
def draw(drag, values, options, solid, view, turned, ids, path):
    # only the slider in hand has a drag value worth having: the others' are
    # from when they were last dragged
    held = {t["prop_id"] for t in ctx.triggered}
    values = [d if d is not None and json.dumps(i, sort_keys=True, separators=(",", ":"))
              + ".drag_value" in held else v for d, v, i in zip(drag, values, ids)]
    x = _vector(values, ids)
    if x is None:
        return no_update
    m = model(with_options(load(path)[1], options))
    camera = turned[1] if turned and turned[0] == view[1] else VIEWS[view[0]]
    return view_3d(m, x, bool(solid), camera, view[1])


@callback(Output("metrics", "children"),
          Input(VAR, "value"), Input("options", "value"), State(VAR, "id"), State("design", "value"),
          running=[(Output("status", "children"),
                    "Working\u2026 (new options take about a minute to compile)", "")])
def measure(values, options, ids, path):
    x = _vector(values, ids)
    if x is None:
        return no_update
    x0, config = load(path)
    try:
        m = model(with_options(config, options), True)
        return metrics_view(m.metrics(x), model(config, True).metrics(x0), m.limits)
    except Exception as e:
        traceback.print_exc()
        return html.Pre(f"The model failed on this design:\n{e}", style={"whiteSpace": "pre-wrap"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("design", nargs="?", default=DEFAULT, help=f"a design file, or '{ACRO}'")
    ap.add_argument("--port", type=int, default=8050)
    args = ap.parse_args()
    start = args.design
    if start != ACRO:
        start = os.path.relpath(os.path.abspath(start), ROOT)
    app = make_app(start)
    print("compiling the model (about a minute) ...", flush=True)
    model(load(start)[1], True)
    print(f"ready -- http://127.0.0.1:{args.port}", flush=True)
    app.run(debug=False, port=args.port)


if __name__ == "__main__":
    main()
