"""Acro performance vs cruise efficiency: a Pareto sweep of the aero3d
objective over EFFICIENCY_WEIGHT.

    uv run python -m airfoil.pareto [--weights 0 0.25 0.5 1 2 4] [--free-wire]
                                    [--out airfoil/pareto.json] [--warm earlier.json ...]

For each weight it runs airfoil.optimize_fast (about a minute each) and
records the design and its parts: the uncommanded-moment score, agility (time
to rotate 30 deg against 150 ms), cruise power (trimmed level flight at
aero3d.CRUISE_SPEED) and L/D, plus the geometry that moved.  --free-wire
lifts the FC-to-motor harness limit, to see what boom length and motor
station the objective wants if longer leads are made.

Each point on the frontier is a design no other run beats on both acro and
power at once; the plot (pareto.html) shows acro = score + AGILITY_WEIGHT *
agility against cruise power.
"""

import argparse
import json
import os
import time

import numpy as np

import airfoil.airfoil_model as am
from airfoil import aero3d, optimize_fast as of
import airfoil.optimize as ao

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEOMETRY = ("span", "root_chord", "break_chord", "tip_chord", "le_sweep_deg",
            "le_sweep_outer_deg", "break_frac", "break_le", "tip_le", "break_z", "tip_z",
            "root_incidence_deg", "break_incidence_deg", "tip_incidence_deg",
            "x_hinge", "x_hinge_out", "motor_y", "motor_standoff_mm", "camber_a1", "break_camber_a1",
            "tip_camber_a1", "root_thickness", "battery_station", "fc_station")


def describe(x):
    import jax.numpy as jnp
    p = jnp.asarray(x)
    r = am.evaluate(p)
    a = am.aero3d_evaluate(p, r)
    c = a["cruise"]
    g = am.unpack(p)
    return {
        "score": float(a["score"]), "agility": float(a["agility"]),
        "acro": float(a["score"] + am.AGILITY_WEIGHT * a["agility"]),
        "departure": float(a["departure"]), "growth": float(a["growth"]), "roll": float(a["roll"]),
        "t30_ms": [float(v) * 1e3 for v in a["t30_mean"]],
        "cruise_power_w": float(c["power"]), "l_over_d": float(c["l_over_d"]),
        "mass_g": float(r["mass"]) * 1e3, "twr": float(r["twr"]),
        "v_stall": float(r["v_stall"]), "static_margin": float(r["static_margin"]),
        "inertia": [float(r[k]) for k in ("i_roll", "i_pitch", "i_yaw")],
        "motor_wire_mm": float(r["motor_wire"]) * 1e3,
        "fc_on_battery": float(r["bay"]["stacked"]),
        "geometry": {k: float(g[k]) for k in GEOMETRY},
        "violations": {k: float(v) for k, v in am.constraints(p).items() if float(v) > 1e-3},
    }


def load_designs(paths):
    """Every point of earlier sweeps as a design vector (older variables
    converted, see airfoil_model.convert_legacy; variables a run did not have
    stay at the baseline)."""
    out = []
    for path in paths:
        with open(path) as f:
            doc = json.load(f)
        for pt in doc["points"]:
            if len(pt["x"]) != len(doc["design_vars"]):
                continue        # written by a mismatched model; unreadable
            out.append(am.design_vector(dict(zip(doc["design_vars"], pt["x"]))))
    return out


def run(weights, free_wire, starts, env_path, warm=()):
    if free_wire:
        am.MAX_MOTOR_WIRE = 1.0
    env = aero3d.load_envelope(env_path) if env_path else None
    points = []
    for w in weights:
        am.EFFICIENCY_WEIGHT = float(w)
        # the compiled cost has the weight baked in at trace time
        import jax
        jax.clear_caches()
        t0 = time.time()
        x, cost, _ = of.solve(starts, 0, ao.ADAM_STEPS, env, warm, log=lambda *a: None)
        pt = {"efficiency_weight": float(w), "cost": float(cost), "seconds": time.time() - t0,
              "x": [float(v) for v in np.asarray(x)], **describe(x)}
        points.append(pt)
        print(f"w {w:5.2f}: acro {pt['acro']:.3f} (score {pt['score']:.3f}, agility {pt['agility']:.2f}, "
              f"departure {pt['departure']:.3f})  "
              f"cruise {pt['cruise_power_w']:.3f} W  L/D {pt['l_over_d']:.1f}  span {pt['geometry']['span']*1e3:.0f} mm  "
              f"sweep {pt['geometry']['le_sweep_deg']:.0f}  motor_y {pt['geometry']['motor_y']*1e3:.0f} mm  "
              f"boom {pt['geometry']['motor_standoff_mm']:.0f} mm  {pt['seconds']:.0f} s", flush=True)
    return points


def frontier(points):
    """Indices of the non-dominated points (lower acro and lower power)."""
    keep = []
    for i, p in enumerate(points):
        if not any((q["acro"] <= p["acro"] and q["cruise_power_w"] <= p["cruise_power_w"]
                    and (q["acro"] < p["acro"] or q["cruise_power_w"] < p["cruise_power_w"]))
                   for q in points):
            keep.append(i)
    return keep


def plot(points, path):
    import plotly.graph_objects as go
    front = set(frontier(points))
    fig = go.Figure()
    for on, name, sym in ((True, "Pareto frontier", "circle"), (False, "dominated", "x")):
        pts = [p for i, p in enumerate(points) if (i in front) == on]
        fig.add_trace(go.Scatter(
            x=[p["cruise_power_w"] for p in pts], y=[p["acro"] for p in pts],
            mode="markers+text", name=name, marker_symbol=sym, marker_size=11,
            text=[f"w={p['efficiency_weight']:g}" for p in pts], textposition="top center",
            hovertext=[f"span {p['geometry']['span']*1e3:.0f} mm, sweep {p['geometry']['le_sweep_deg']:.0f} deg, "
                       f"motors {p['geometry']['motor_y']*1e3:.0f} mm, boom {p['geometry']['motor_standoff_mm']:.0f} mm, "
                       f"L/D {p['l_over_d']:.1f}, {p['mass_g']:.0f} g" for p in pts]))
    fig.update_layout(title="Acro performance vs cruise efficiency (lower is better on both)",
                      xaxis_title="cruise power at %.0f m/s (W, electrical)" % aero3d.CRUISE_SPEED,
                      yaxis_title="acro: uncommanded-moment score + %.2g x agility" % am.AGILITY_WEIGHT)
    fig.write_html(path, include_plotlyjs="cdn")      # ~10 kB, not 5 MB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--free-wire", action="store_true")
    ap.add_argument("--starts", type=int, default=32)
    ap.add_argument("--env", default=os.path.join(ROOT, "airfoil", "envelope_q32.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "airfoil", "pareto.json"))
    ap.add_argument("--warm", nargs="+", default=[],
                    help="earlier sweep json(s) whose points seed every run")
    ap.add_argument("--replot", action="store_true",
                    help="only redraw the html from an existing --out json")
    args = ap.parse_args()
    if args.replot:
        with open(args.out) as f:
            plot(json.load(f)["points"], os.path.splitext(args.out)[0] + ".html")
        return
    points = run(args.weights, args.free_wire, args.starts, args.env, load_designs(args.warm))
    with open(args.out, "w") as f:
        json.dump({"free_wire": args.free_wire, "agility_weight": am.AGILITY_WEIGHT,
                   "design_vars": list(am.DESIGN_VARS),
                   "frontier": frontier(points), "points": points}, f, indent=1)
    plot(points, os.path.splitext(args.out)[0] + ".html")
    print(f"wrote {args.out} and {os.path.splitext(args.out)[0]}.html; frontier: "
          f"{[points[i]['efficiency_weight'] for i in frontier(points)]}")


if __name__ == "__main__":
    main()
