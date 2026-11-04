"""The FPV cruiser: the tailsitter rebuilt to cover a set distance fast.

    uv run python -m airfoil.fpv_cruiser report --warm airfoil/pod_build.json
    uv run python -m airfoil.fpv_cruiser screen --battery 18650 --warm a.json [--out s.json]
    uv run python -m airfoil.fpv_cruiser sim --warm a.json --name fpv_x   (sim/wings/fpv_x.json)
    uv run python -m airfoil.fpv_cruiser multistart --out a.json [--starts 256] [--warm b.json ...]
    uv run python -m airfoil.fpv_cruiser repair --warm a.json --out b.json
    uv run python -m airfoil.fpv_cruiser es --warm b.json --out c.json [--minutes 20]

The same airframe model, packaging, linkage and stability checks as the
acro designs (airfoil_model, lateral), with:

  hardware   HGLRC Specter 1202.5 motors, 11000 kV on HQ 65 mm 2-blade props
             by default (sim/powertrain.py "ex1202_hq65", fitted to HGLRC's
             bench table for that pair) or --kv / --prop, throttle capped to
             hold each ESC channel to ESC_MAX_CURRENT; a 680 mAh 1S LiPo or a
             3000 mAh 18650 (--battery, BATTERIES); and the built wing's
             avionics plus a 10 g VTX and camera (4 g camera at the nose, the
             VTX with the FC) and a 5 g GPS with the FC.
  objective  the time to fly DISTANCE on USABLE_ENERGY: the fastest level
             cruise speed whose DISTANCE / V x electrical power fits in it,
             and at which full-throttle thrust (at the end-of-flight cell
             voltage) still covers the drag.  Speeds are tried on V_GRID;
             the answer is the last crossing of feasible to infeasible,
             interpolated.
  relaxed    no aerobatic envelope score, agility, logged-departure or
             departure-growth terms; hover pitch and roll authority floored
             at 17 rad/s^2 (30 deg in 250 ms, attitude hold) not 47.
  kept       every packaging, linkage, print, wire, prop-clearance and
             thickness constraint; TWR 1.3; hand-launch stall speed; the
             stall break, outer-panel stall margin and roll in sideslip at
             the edge of stall; the closed-loop pitch and lateral pole
             checks at the 9 m/s cruise -- and, because pitch stiffness grows
             with dynamic pressure, the same pitch and lateral pole checks
             again at the chosen cruise speed (lateral.envelope_pitch /
             envelope_lateral on that one state), and elevon trim there
             inside MAX_TRIM_DEFLECTION.

The design files record the options they were made with ("config"); pass
the same --battery / --prop / --kv to every later mode on them.

Nothing here is the acro objective's business, so configure() rewrites the
module state of airfoil_model and sim.powertrain: run it in its own process.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

DISTANCE = 10000.0              # m
# The cells.  Energy is mAh x the mean cell voltage under load x the share
# drawn, with no reserve for the vertical launch, climb-out and landing: the
# 10 km is the whole flight.  v_end is the cell at the end of the flight, for
# the thrust-available check; v_full the charged cell, for the ESC's current
# limit (duty_cap).  Sizes are boxes: the 18650's cylinder is packaged as its
# square.
#   lipo680  a typical 680 mAh 1S pouch, ASSUMED: weigh and measure the one on
#            hand.  85% drawn less a 5% reserve (7.3 kJ) left every design
#            searched ~10% short of 10 km, so 93% and no reserve (8.4 kJ).
#   18650    a 3000 mAh Li-ion 18650 at 50 g, drawn from 4.2 V to ~2.9 V
#            (90%) at a 3.55 V mean; ~1-2 C here, well inside such a cell.
BATTERIES = {
    "lipo680": dict(mah=680.0, mass=0.0180, dims=(0.061, 0.018, 0.0085),
                    v_mean=3.7, usable=0.93, v_end=3.5, v_full=4.2),
    "18650": dict(mah=3000.0, mass=0.0500, dims=(0.065, 0.018, 0.018),
                  v_mean=3.55, usable=0.90, v_end=3.1, v_full=4.2),
}
ESC_MAX_CURRENT = 12.0          # A per channel, the AIO board's ESC
# Set by configure(): the cell's energy and end-of-flight voltage.
USABLE_ENERGY = None            # J
V_END = None                    # V
# Specter 1202.5: 4.4 g with leads, 15.3 mm bell.  The default prop is the
# HQ 65 mm 2-blade, 0.39 g.
MOTOR_BARE = 0.0044             # kg
MOTOR_BELL_DIAMETER = 0.0153    # m
MOTOR_LENGTH = 0.0105           # m, mount face to the bell's top
MOTOR_SHAFT_PROUD = 0.0040      # m
PAYLOAD_MASS = 0.010 + 0.005    # kg: VTX and camera, GPS
PAYLOAD_NOSE_MASS = 0.004       # kg: the camera, at the nose
HOVER_AUTHORITY = 17.0          # rad/s^2, pitch and roll in hover

V_GRID = np.linspace(8.0, 32.0, 17)   # m/s, 1.5 apart
TRIM_TOL = 0.01                 # trim residual a speed may leave (aero3d)
CONFIG = {}                     # what configure() was last given


def configure(battery="lipo680", prop=None, kv=11000.0):
    """Point airfoil_model and sim.powertrain at the cruiser: ``battery`` a
    BATTERIES key, ``prop`` (diameter m, pitch m, blades, mass kg) or None for
    the bench-fitted HQ 65 mm, ``kv`` the Specter 1202.5's winding."""
    global USABLE_ENERGY, V_END
    import airfoil.airfoil_model as am
    from sim import powertrain as pt
    b = BATTERIES[battery]
    CONFIG.clear()
    CONFIG.update(battery=battery, prop=list(prop) if prop else None, kv=kv)
    USABLE_ENERGY = b["mah"] * 3.6 * b["v_mean"] * b["usable"]
    V_END = b["v_end"]
    pt.use("ex1202_hq65")
    if prop is not None:
        pt.__dict__.update(pt.propeller(*prop[:3]))
    pt.__dict__.update(pt.specter_1202(kv))
    pt.BATTERY_VOLTAGE = b["v_mean"]
    pt.DUTY_MAX = pt.duty_cap(ESC_MAX_CURRENT, b["v_full"])
    prop_mass = prop[3] if prop is not None else 0.00039
    motor_each = MOTOR_BARE + prop_mass
    am.OBJECTIVE = "range_time"
    am.PROP_DIAMETER = pt.PROP_DIAMETER
    am.THRUST_PER_MOTOR = float(pt.full_throttle_thrust(0.0, b["v_mean"])) / am.G
    am.BATTERY_MASS = b["mass"]
    am.BATTERY_LENGTH, am.BATTERY_WIDTH, am.BATTERY_THICKNESS = b["dims"]
    am.MOTOR_MASS = 2 * motor_each
    am.MOTOR_BELL_DIAMETER = MOTOR_BELL_DIAMETER
    am.MOTOR_LENGTH = MOTOR_LENGTH
    am.MOTOR_SHAFT_PROUD = MOTOR_SHAFT_PROUD
    am.MOTOR_BODY_LENGTH = MOTOR_LENGTH + 0.5 * MOTOR_SHAFT_PROUD
    am.MOTOR_CG_AHEAD_OF_MOUNT = (MOTOR_BARE * 0.5 * MOTOR_LENGTH
                                 + prop_mass * am.MOTOR_BODY_LENGTH) / motor_each
    am.PAYLOAD_MASS, am.PAYLOAD_NOSE_MASS = PAYLOAD_MASS, PAYLOAD_NOSE_MASS
    am.FIXED_MASS = (am.BATTERY_MASS + am.MOTOR_MASS + am.AVIONICS_MASS
                     + am.SERVO_MASS + am.PAYLOAD_MASS)
    am.MIN_ALPHA_PITCH_HOVER = am.MIN_ALPHA_ROLL_HOVER = HOVER_AUTHORITY
    # the cost's own jit was traced against the old state, if at all
    am.cost_jit = jax.jit(am.cost)
    am.constraints_jit = jax.jit(am.constraints)


def _at(v, V, y):
    """y (on V_GRID) linearly interpolated at v."""
    return jnp.interp(v, V, y)


def speed_terms(am, p, r):
    """The objective (minutes for DISTANCE) and the speed-dependent penalties."""
    from airfoil import aero3d, lateral
    from sim import powertrain as pt, wing_jax
    g = am.unpack(p)
    w = lateral.strip_wing(am, g, r)
    s = wing_jax.strips(w)
    V = jnp.asarray(V_GRID)
    cr = jax.vmap(lambda v: aero3d.cruise(am, w, s, r["mass"], v))(V)
    t_avail = 2.0 * pt.full_throttle_thrust(V, V_END, xp=jnp)
    energy = DISTANCE / V * cr["power"]
    slack = jnp.minimum(1.0 - energy / USABLE_ENERGY,
                        1.0 - cr["drag"] / jnp.maximum(t_avail, 1e-6))
    slack = slack - 10.0 * jnp.maximum(cr["trim_residual"] - TRIM_TOL, 0.0)
    ok = slack >= 0.0
    a, b = slack[:-1], slack[1:]
    frac = a / jnp.where(a - b != 0.0, a - b, 1.0)
    cross = jnp.where(ok[:-1] & ~ok[1:], V[:-1] + frac * (V[1:] - V[:-1]), 0.0)
    v_best = jnp.maximum(jnp.max(cross), jnp.where(ok[-1], V[-1], 0.0))
    feasible = v_best > 0.0
    v_use = jnp.where(feasible, v_best, V[0])
    # with no feasible speed, how far the best one is from it
    miss = jnp.where(feasible, 0.0, -jnp.max(slack))

    # Stability at the chosen speed, trimmed, wings level and in 10 deg of
    # sideslip, thrust = half the drag each.
    alpha = _at(v_use, V, cr["alpha"])
    drag = _at(v_use, V, cr["drag"])
    st = {"airspeed": jnp.full(3, v_use), "alpha": jnp.full(3, alpha),
          "beta": jnp.array([0.0, 10.0, -10.0]), "thrust": jnp.full(3, 0.5 * drag)}
    m_pitch = lateral.envelope_pitch(am, g, r, st)
    m_lat = lateral.envelope_lateral(am, g, r, st)
    pitch_short = jnp.maximum(0.0, lateral.CL_MIN_POLE_RATE - jnp.min(m_pitch)) / lateral.CL_MIN_POLE_RATE
    lat_short = jnp.maximum(0.0, lateral.CL_LAT_MIN_RATE - jnp.min(m_lat)) / lateral.CL_LAT_MIN_RATE
    trim = am._excess(jnp.abs(_at(v_use, V, cr["elevon"])), am.MAX_TRIM_DEFLECTION)
    minutes = DISTANCE / v_use / 60.0
    return {
        "cost": minutes, "minutes": minutes, "v_cruise": v_best,
        "penalty": miss ** 2 + pitch_short ** 2 + lat_short ** 2 + trim ** 2,
        "violations": {"no_feasible_speed": miss, "fast_pitch_poles": pitch_short,
                       "fast_lateral_poles": lat_short, "fast_trim": trim},
        "pitch_margin": jnp.min(m_pitch), "lateral_margin": jnp.min(m_lat),
        "grid": {"V": V, "power_w": cr["power"], "drag_n": cr["drag"],
                 "thrust_avail_n": t_avail, "energy_j": energy, "alpha": cr["alpha"],
                 "elevon": cr["elevon"], "trim_residual": cr["trim_residual"]},
    }


def describe(x):
    import airfoil.airfoil_model as am
    from airfoil import pareto
    p = jnp.asarray(x)
    r = am.evaluate(p)
    t = speed_terms(am, p, r)
    g = am.unpack(p)
    grid = {k: [round(float(v), 3) for v in vals] for k, vals in t["grid"].items()}
    from sim import powertrain as pt
    return {
        "config": dict(CONFIG),
        "minutes_10km": float(t["minutes"]), "v_cruise": float(t["v_cruise"]),
        "duty_max": float(pt.DUTY_MAX),
        "mass_g": float(r["mass"]) * 1e3, "twr": float(r["twr"]),
        "v_stall": float(r["v_stall"]), "static_margin": float(r["static_margin"]),
        "fast_pitch_margin": float(t["pitch_margin"]),
        "fast_lateral_margin": float(t["lateral_margin"]),
        "motor_wire_mm": float(r["motor_wire"]) * 1e3,
        "geometry": {k: float(g[k]) for k in pareto.GEOMETRY},
        "mass_items_g": {k: float(m) * 1e3 for k, (m, _) in am.mass_items(
            *[g[k] for k in ("span", "root_chord", "tip_chord", "root_thickness",
                             "tip_thickness", "le_sweep_deg", "battery_station",
                             "servo_chord_frac", "servo_span_frac", "motor_standoff",
                             "motor_y")],
            pf=am.planform_of(g), fc_station_frac=g["fc_station"]).items()},
        "grid": grid,
        "violations": {k: float(v) for k, v in {**am.constraints(p), **t["violations"]}.items()
                       if float(v) > 1e-3},
    }


def write(path, xs, note=""):
    import airfoil.airfoil_model as am
    pts = [{"cost": float(am.cost(jnp.asarray(x))), "x": [float(v) for v in x], **describe(x)}
           for x in xs]
    with open(path, "w") as f:
        json.dump({"note": note, "config": dict(CONFIG), "design_vars": list(am.DESIGN_VARS),
                   "points": pts}, f, indent=1)
    for q in pts:
        print(f"cost {q['cost']:.3f}  10 km in {q['minutes_10km']:.2f} min at "
              f"{q['v_cruise']:.2f} m/s  {q['mass_g']:.1f} g  TWR {q['twr']:.2f}  "
              f"stall {q['v_stall']:.2f} m/s  violations {q['violations']}", flush=True)
    print(f"wrote {path}", flush=True)


# Props screened: catalogue props 50-77 mm (multirotor/data/prop_datasheets.csv),
# not ducted, as (name, diameter m, pitch m, blades, mass kg); and windings.
SCREEN_KV = (8000.0, 9000.0, 10000.0, 11000.0, 12000.0, 13000.0, 14000.0,
             15000.0, 17000.0, 19000.0)


def _catalogue_props():
    import csv
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "multirotor", "data", "prop_datasheets.csv")
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            if not row["pitch_mm"] or "ducted" in row["name"].lower():
                continue
            d = float(row["diameter_mm"])
            if 50.0 <= d <= 77.0:
                out.append((row["name"], d / 1e3, float(row["pitch_mm"]) / 1e3,
                            int(row["blade_count"]), float(row["mass_g"] or 0.5) / 1e3))
    return out


def screen(x, battery):
    """Every catalogue prop x SCREEN_KV winding on one airframe: its trimmed
    drag curve is the propulsion's load, so only the powertrain changes
    (mass by the props' difference, ignored by the drag).  The airframe is
    not re-checked against a new prop diameter: re-optimize the picks."""
    import airfoil.airfoil_model as am
    from airfoil import aero3d, lateral
    from sim import powertrain as pt, wing_jax
    configure(battery)
    p = jnp.asarray(x)
    r = am.evaluate(p)
    w = lateral.strip_wing(am, am.unpack(p), r)
    s = wing_jax.strips(w)
    V = np.arange(8.0, 34.01, 0.25)
    cr = jax.jit(jax.vmap(lambda v: aero3d.cruise(am, w, s, r["mass"], v)))(jnp.asarray(V))
    ok_trim = np.asarray(cr["trim_residual"]) <= TRIM_TOL
    drag = np.asarray(cr["drag"])
    b = BATTERIES[battery]
    rows = []
    for name, d, pitch, blades, pmass in _catalogue_props():
        prop = pt.propeller(d, pitch, blades)
        for kv in SCREEN_KV:
            pt.use("ex1202_hq65")
            pt.__dict__.update(prop)
            pt.__dict__.update(pt.specter_1202(kv))
            pt.BATTERY_VOLTAGE = b["v_mean"]
            pt.DUTY_MAX = pt.duty_cap(ESC_MAX_CURRENT, b["v_full"])
            mass = float(r["mass"]) + 2 * (pmass - 0.00039)
            twr = 2 * pt.full_throttle_thrust(0.0, b["v_mean"]) / (mass * am.G)
            power = pt.electrical_power(drag, V)
            fits = (ok_trim & (DISTANCE / V * power <= USABLE_ENERGY)
                    & (drag <= 2 * pt.full_throttle_thrust(V, V_END)))
            v_best = V[fits].max() if fits.any() and twr >= am.MIN_TWR else 0.0
            i = np.searchsorted(V, v_best)
            rows.append(dict(prop=name, d_mm=d * 1e3, pitch_mm=pitch * 1e3, blades=blades,
                             kv=kv, duty_max=pt.DUTY_MAX, twr=twr, v=v_best,
                             minutes=DISTANCE / v_best / 60 if v_best else None,
                             power_w=float(power[i]) if v_best else None,
                             limit=("energy" if v_best and DISTANCE / v_best * power[i + 1]
                                    > USABLE_ENERGY else "thrust") if v_best else "-"))
    rows.sort(key=lambda q: -q["v"])
    for q in rows[:40]:
        print(f"{q['prop']:38s} {q['d_mm']:5.1f} x {q['pitch_mm']:5.1f} x{q['blades']}  "
              f"{q['kv']:6.0f} kV  duty {q['duty_max']:.2f}  TWR {q['twr']:.2f}  "
              f"{q['v']:5.2f} m/s  {q['minutes'] or 0:5.2f} min  "
              f"{q['power_w'] or 0:5.1f} W  {q['limit']}")
    return rows


# 65 mm 2-blade, 0.39 g: a rod about its centre, m R^2 / 3 (the as-built's
# 51 mm 3-blade is 1.15e-7 the same way)
PROP_INERTIA = 0.00039 * 0.0325 ** 2 / 3.0      # kg m^2


def sim_wing(x, name, label):
    """sim/wings/<name>.json for the configured cruiser: the airframe as
    sim.wing_variants writes any optimizer design (geometry, mass, CG and
    inertia with the payload, layout), with this powertrain, cell and
    avionics in place of the as-built's, and its own simplified mesh."""
    import os
    import airfoil.airfoil_model as am
    from sim import powertrain as pt, wing_mesh, wing_variants as wv
    with open(wv.AS_BUILT) as f:
        doc = json.load(f)
    d = wv.from_design(dict(zip(am.DESIGN_VARS, [float(v) for v in x])), label)(doc)
    b = BATTERIES[CONFIG["battery"]]
    sc = pt.sim_config()
    d["propDiameter"] = pt.PROP_DIAMETER
    # the powertrain is fitted to its own bench table: no correction on it
    d["thrustScale"] = 1.0
    d["motor"] = sc["motor"]
    d["propeller"] = dict(d["propeller"], bladeCount=2, inertia=PROP_INERTIA, **sc["prop_coeffs"])
    d["avionicsCurrent"] = pt.AVIONICS_CURRENT
    d["aero"]["parasiteCdA"] = pt.PARASITE_CDA
    d["battery"] = dict(d["battery"], capacityCharged=b["mah"], capacity=b["mah"])
    d["hinge"] = wing_mesh.generate(d, os.path.join(wv.OUT_DIR, name))
    d["meshDir"] = name
    path = os.path.join(wv.OUT_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    print(f"wrote {path}")


def main():
    from airfoil import optimize_es as oe
    # airfoil_model.cost reads the imported module, not this __main__ copy
    from airfoil import fpv_cruiser as fc
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("report", "screen", "sim", "multistart", "repair", "es"))
    ap.add_argument("--name", help="sim: sim/wings/<name>.json")
    ap.add_argument("--battery", default="lipo680", choices=tuple(BATTERIES))
    ap.add_argument("--prop", type=float, nargs=4, metavar=("D_MM", "PITCH_MM", "BLADES", "MASS_G"),
                    help="default: the bench-fitted HQ 65 mm 2-blade")
    ap.add_argument("--kv", type=float, default=11000.0, help="Specter 1202.5 winding")
    ap.add_argument("--out")
    ap.add_argument("--warm", nargs="+", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--starts", type=int, default=256)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--env", default="airfoil/envelope_q32.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="VAR=VALUE")
    ap.add_argument("--minutes", type=float, default=20.0)
    args = ap.parse_args()
    prop = None if args.prop is None else (args.prop[0] / 1e3, args.prop[1] / 1e3,
                                            int(args.prop[2]), args.prop[3] / 1e3)
    if args.mode == "screen":
        rows = fc.screen(oe.load_designs(args.warm)[0], args.battery)
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"battery": args.battery, "airframe": args.warm[0], "rows": rows},
                          f, indent=1)
        return
    fc.configure(args.battery, prop, args.kv)
    oe.write = fc.write                  # report the cruiser's numbers
    if args.mode == "sim":
        x = oe.load_designs(args.warm)[0]
        q = fc.describe(x)
        fc.sim_wing(x, args.name,
                    f"FPV cruiser, {args.battery}: 10 km in {q['minutes_10km']:.1f} min "
                    f"at {q['v_cruise']:.1f} m/s, {q['mass_g']:.0f} g")
        return
    if args.mode == "report":
        for x in oe.load_designs(args.warm):
            print(json.dumps(fc.describe(x), indent=1))
        return
    if not args.out or (args.mode != "multistart" and not args.warm):
        ap.error("needs --out (and --warm unless multistart)")
    {"multistart": oe.multistart, "repair": oe.repair, "es": oe.es}[args.mode](args)


if __name__ == "__main__":
    main()
