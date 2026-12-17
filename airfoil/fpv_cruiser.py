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
             avionics plus the FPV payload (CAMERA_MASS ... DIPOLE_MASS): the
             camera at the nose, the VTX packaged in its own pocket
             (vtx_station), the GPS and antennas with the FC; printed in
             --material.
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

  --goal     speed (the above), endurance (the longest flight that still
             covers DISTANCE), or range (the farthest flight on the energy,
             at its own best speed, nothing else required).  The time to
             DISTANCE is a cliff -- a design short of it has no feasible
             speed at all -- so range is the goal to search other basins on;
             score what it finds on speed after.
  --friction share of cd0 that is skin friction (airfoil_model.CD0_FRICTION_SHARE).
             The simulator's strips put all of cd0 on the flow normal to the
             quarter chord, which makes sweep cut profile drag by cos^3 (0.58
             at 40 deg); friction acts on the whole surface velocity.
  --max-sweep  an unswept platform: the outer panel's quarter chord no
             further back than this (deg) and the swept centre no wider than
             airfoil_model.MAX_POD_FRAC of the semi-span, as constraints
             ("outer_sweep", "pod_width"), not bounds.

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
#   lipo680  the 680 mAh 1S pouch: 84.4 x 17 x 7 mm, the 480's section and
#            longer (Onshape "Mini 1S Plane": "680 mah 1s batt"; the 17 mm is
#            the bag's, the cell itself 15.5, sim.wing_cad BAY_W); its mass
#            ASSUMED: weigh the one on
#            hand.  85% drawn less a 5% reserve (7.3 kJ) left every design
#            searched ~10% short of 10 km, so 93% and no reserve (8.4 kJ).
#   18650    a 3000 mAh Li-ion 18650 at 50 g, drawn from 4.2 V to ~2.9 V
#            (90%) at a 3.55 V mean; ~1-2 C here, well inside such a cell.
BATTERIES = {
    "lipo680": dict(mah=680.0, mass=0.0180, dims=(0.0844, 0.017, 0.007),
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
# Its mount: 4 x M2 on a 9 mm circle (the diagonal of a 6.4 mm square), as on
# the thrust stand (thrust_stand/thrust_stand.scad).  The screw heads behind
# the flange reach 6.5 mm out, so the nacelle is the bell's width, not the
# as-built 11 mm.
MOTOR_MOUNT = {"holes": 4, "circle": 0.009, "screwDiameter": 0.002, "angleDeg": 45.0}
BOOM_DIAMETER = 0.015           # m
# What sim.wing_cad builds the pockets from, written into the sim config
# (sim_wing) and set on airfoil_model there before it builds.
CAD_CONSTANTS = ("BATTERY_LENGTH", "BATTERY_WIDTH", "BATTERY_THICKNESS",
                 "MOTOR_BELL_DIAMETER", "MOTOR_LENGTH", "MOTOR_SHAFT_PROUD",
                 "MOTOR_BODY_LENGTH", "BOOM_DIAMETER", "PROP_DIAMETER",
                 "VTX_SIZE", "CAMERA_LENGTH", "CAMERA_SIZE", "CAMERA_FACE_X",
                 "CAMERA_PIVOT", "CAMERA_BARREL", "CAMERA_TILT", "CAMERA_CLEAR")
# The payload, weighed: the camera at the nose (its lens at the leading
# edge, its 15.5 mm body behind it); the VTX in its own pocket on the
# centreline (airfoil_model.VTX_*: vtx_station places it); and in the belly
# skin with the board, the GPS and the VTX's lollipop antenna either side of
# the centreline (2 g against 3 g, so the GPS 2/3 as far out) and the
# receiver's 60 mm T dipole across it.  The dipole is ASSUMED 1 g: weigh it.
CAMERA_MASS = 0.0035            # kg
CAMERA_LENGTH = 0.0155          # m, lens face to the back of the body
VTX_MASS = 0.006                # kg
GPS_MASS = 0.003                # kg, 15 x 15 x 4 mm
LOLLIPOP_MASS = 0.002           # kg
DIPOLE_MASS = 0.001             # kg, ASSUMED
# The camera, the VTX, the cell and the board share one cavity under one
# cover, with no walls between them: everything is wired up before it goes
# in.  The VTX only keeps clear of the cell's bay (its connector's room) and
# of the camera and the board.
VTX_CELL_GAP = 0.0              # m
VTX_GAP = 0.0005                # m
# The VTX may rest on the cell, ahead of the board on it (not on the board).
VTX_ON_CELL = True
# The bay cover under the cell, at its thickest (sim.wing_cad COVER_AFT), and
# its clearance: the cell rests on it.
BATTERY_COVER = 0.0018 + 0.0003  # m
PAYLOAD_MASS = CAMERA_MASS + VTX_MASS + GPS_MASS + LOLLIPOP_MASS + DIPOLE_MASS
PAYLOAD_NOSE_MASS = CAMERA_MASS
# The camera's lens face this far into the nose (airfoil_model.CAMERA_*): its
# path over CAMERA_TILT has to stay under the top skin (sim.wing_cad cuts it).
# The lens at the leading edge; it tilts down to 45 deg only.  (sim.wing_cad
# places the camera itself, so that the lens is flush with the skin both
# level and at -45 deg; this is its position for the mass and the VTX.)
CAMERA_FACE_X = 0.0             # m aft of the root LE
CAMERA_TILT = (0.0, -45.0)      # deg, nose-down negative
# Measured off its model (Onshape "Protos": Camera): a 9 mm lens barrel 10.5 mm
# long ahead of a 14 x 12 x 5 mm body, the side screws' axis 5.9 mm ahead of
# the body's back face (9.6 mm behind the lens face) at mid height.  Turning
# about it the body stays inside ~8.5 mm; the barrel swings out ahead and down.
CAMERA_PIVOT = 0.0096           # m
CAMERA_BARREL = (0.0105, 0.0045)  # m, long and radius
PAYLOAD_NOSE_X = CAMERA_FACE_X + 0.5 * CAMERA_LENGTH   # m aft of the root LE
HOVER_AUTHORITY = 17.0          # rad/s^2, pitch and roll in hover

V_GRID = np.linspace(8.0, 32.0, 17)   # m/s, 1.5 apart
TRIM_TOL = 0.01                 # trim residual a speed may leave (aero3d)
CONFIG = {}                     # what configure() was last given


def configure(battery="lipo680", prop=None, kv=11000.0, material="lwpla", direct_drive=False,
              goal="speed", cell_across=False):
    """Point airfoil_model and sim.powertrain at the cruiser: ``battery`` a
    BATTERIES key, ``prop`` (diameter m, pitch m, blades, mass kg) or None for
    the bench-fitted HQ 65 mm, ``kv`` the Specter 1202.5's winding,
    ``material`` an airfoil_model.MATERIALS key, ``direct_drive`` the
    servos on the hinge (airfoil_model.DIRECT_DRIVE) as pod_abs's are."""
    global USABLE_ENERGY, V_END, GOAL
    import airfoil.airfoil_model as am
    from sim import powertrain as pt
    b = BATTERIES[battery]
    CONFIG.clear()
    CONFIG.update(battery=battery, prop=list(prop) if prop else None, kv=kv, material=material,
                  direct_drive=bool(direct_drive), goal=goal)
    if cell_across:
        CONFIG["cell_across"] = True
    GOAL = goal
    am.DIRECT_DRIVE = bool(direct_drive)
    am.use_material(material)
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
    if cell_across:
        # the cell across the span, centred, its long side along y: the
        # model's cell is a box by its extent along the chord (LENGTH) and
        # across it (WIDTH), so turning it is swapping the two.  ASSUMED
        # good enough to find the platform: the leads leave its end, now
        # out at y = +-length/2, which the lead-reach checks do not know
        am.BATTERY_LENGTH, am.BATTERY_WIDTH = am.BATTERY_WIDTH, am.BATTERY_LENGTH
    am.MOTOR_MASS = 2 * motor_each
    am.MOTOR_BELL_DIAMETER = MOTOR_BELL_DIAMETER
    am.MOTOR_LENGTH = MOTOR_LENGTH
    am.MOTOR_SHAFT_PROUD = MOTOR_SHAFT_PROUD
    am.MOTOR_BODY_LENGTH = MOTOR_LENGTH + 0.5 * MOTOR_SHAFT_PROUD
    am.BOOM_DIAMETER = BOOM_DIAMETER
    am.MOTOR_CG_AHEAD_OF_MOUNT = (MOTOR_BARE * 0.5 * MOTOR_LENGTH
                                 + prop_mass * am.MOTOR_BODY_LENGTH) / motor_each
    am.PAYLOAD_MASS, am.PAYLOAD_NOSE_MASS = PAYLOAD_MASS, PAYLOAD_NOSE_MASS
    am.PAYLOAD_NOSE_X = PAYLOAD_NOSE_X
    am.GPS_ON_FC = None                  # its GPS is behind the bay (sim.wing_cad payload)...
    am.GPS_BELLY = am.GPS_BELLY_FPV      # ...packaged there
    am.VTX_MASS, am.CAMERA_LENGTH, am.VTX_CELL_GAP = VTX_MASS, CAMERA_LENGTH, VTX_CELL_GAP
    am.VTX_GAP, am.CAMERA_FACE_X, am.VTX_ON_CELL = VTX_GAP, CAMERA_FACE_X, VTX_ON_CELL
    am.BATTERY_COVER = BATTERY_COVER
    am.CAMERA_PIVOT, am.CAMERA_BARREL, am.CAMERA_TILT = CAMERA_PIVOT, CAMERA_BARREL, CAMERA_TILT
    am.FIXED_MASS = (am.BATTERY_MASS + am.MOTOR_MASS + am.AVIONICS_MASS
                     + am.SERVO_MASS + am.PAYLOAD_MASS)
    am.MIN_ALPHA_PITCH_HOVER = am.MIN_ALPHA_ROLL_HOVER = HOVER_AUTHORITY
    # nothing to re-jit: am.cost_jit and am.constraints_jit are export_cache
    # wrappers that key on the constants set above


def _at(v, V, y):
    """y (on V_GRID) linearly interpolated at v."""
    return jnp.interp(v, V, y)


# What the cruiser is optimized for: "speed", the least time to fly DISTANCE;
# or "endurance", the longest flight on USABLE_ENERGY at the speed that gives
# it, so long as some speed still covers DISTANCE.  Level cruise either way,
# no reserve for launch and landing.
GOAL = "speed"
ENDURANCE_STALL_MARGIN = 1.2    # the endurance speed at least this times the stall speed


def speed_terms(am, p, r):
    """The objective (GOAL) and the speed-dependent penalties."""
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
    # Endurance: at each speed where it trims level and the thrust covers the
    # drag, how long the energy lasts; the best of them (refined by a parabola
    # through the grid's best and its neighbours), and the range there.
    flies = ((jnp.minimum(1.0 - cr["drag"] / jnp.maximum(t_avail, 1e-6),
                          TRIM_TOL - cr["trim_residual"]) >= 0.0)
             & (V >= ENDURANCE_STALL_MARGIN * r["v_stall"])
             # a cruise solve that diverged (drag <= 0, or power under the
             # avionics' own) is not flight: it scored millions of km of
             # range once, an exploit of the range goal
             & (cr["drag"] > 0.0) & (cr["power"] > 1.0))
    t_air = USABLE_ENERGY / jnp.maximum(cr["power"], 1e-6) / 60.0          # min
    t_ok = jnp.where(flies, t_air, 0.0)
    k = jnp.clip(jnp.argmax(t_ok), 1, len(V_GRID) - 2)
    y0, y1, y2 = t_ok[k - 1], t_ok[k], t_ok[k + 1]
    den = y0 - 2.0 * y1 + y2
    off = jnp.where(den < 0.0, jnp.clip(0.5 * (y0 - y2) / jnp.where(den < 0.0, den, -1.0), -1.0, 1.0), 0.0)
    endurance = jnp.max(t_ok)
    v_end = jnp.where(endurance > 0.0, V[k] + off * (V[1] - V[0]), V[0])
    range_km = jnp.max(jnp.where(flies, t_air * 60.0 * V, 0.0)) / 1e3
    if GOAL == "endurance":
        short = jnp.maximum(0.0, 1.0 - range_km * 1e3 / DISTANCE)
        miss = jnp.where(endurance > 0.0, short, 1.0)
        v_use = v_end
    # Range: the farthest it flies on the energy, at the speed that does it,
    # with no distance to make.  Smooth where the time to DISTANCE is a cliff
    # (a design short of it by a metre has no feasible speed): a search goal
    # for reaching other basins, the result scored on DISTANCE after.
    reach = jnp.where(flies, t_air * 60.0 * V, 0.0)
    v_range = V[jnp.argmax(reach)]
    if GOAL == "range":
        miss = jnp.where(range_km > 0.0, 0.0, 1.0)
        v_use = v_range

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
    minutes = DISTANCE / jnp.where(feasible, v_best, V[0]) / 60.0
    return {
        "cost": (-endurance if GOAL == "endurance" else -range_km if GOAL == "range"
                 else minutes),
        "minutes": minutes, "v_cruise": v_best,
        "endurance_min": endurance, "v_endurance": v_end, "range_km": range_km,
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
        "endurance_min": float(t["endurance_min"]), "v_endurance": float(t["v_endurance"]),
        "range_km": float(t["range_km"]),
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
            pf=am.planform_of(g), fc_station_frac=g["fc_station"],
            vtx_station_frac=g["vtx_station"]).items()},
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
              f"{q['v_cruise']:.2f} m/s, aloft {q['endurance_min']:.1f} min at {q['v_endurance']:.1f} m/s "
              f"(range {q['range_km']:.1f} km)  {q['mass_g']:.1f} g  TWR {q['twr']:.2f}  "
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
    d = wv.from_design(dict(zip(am.DESIGN_VARS, [float(v) for v in x])), label,
                       material=CONFIG["material"], direct_drive=CONFIG["direct_drive"])(doc)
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
    d["components"] = {
        "constants": {k: getattr(am, k) for k in CAD_CONSTANTS},
        "motorMount": MOTOR_MOUNT,
        "payload": {"cameraMass": CAMERA_MASS, "vtxMass": VTX_MASS, "gpsMass": GPS_MASS,
                    "lollipopMass": LOLLIPOP_MASS, "dipoleMass": DIPOLE_MASS},
    }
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
    ap.add_argument("--material", default="lwpla", help="airfoil_model.MATERIALS key")
    ap.add_argument("--direct-drive", action="store_true", help="servos on the hinge, as pod_abs")
    ap.add_argument("--goal", default="speed", choices=("speed", "endurance", "range"),
                    help="least time for DISTANCE, or longest flight that can still cover it, "
                         "or farthest flight (a smooth search goal)")
    ap.add_argument("--cell-across", action="store_true",
                    help="the cell lies across the span (its long side along y)")
    ap.add_argument("--max-sweep", type=float, default=None,
                    help="an unswept platform: the outer panel's quarter chord at most this "
                         "far back, deg, and the swept centre at most 30%% of the semi-span")
    ap.add_argument("--friction", type=float, default=None,
                    help="share of cd0 that is skin friction, on the whole surface velocity "
                         "(airfoil_model.CD0_FRICTION_SHARE; 0, the simulator's model, by default)")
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
    fc.configure(args.battery, prop, args.kv, args.material, args.direct_drive, args.goal,
                 args.cell_across)
    if args.friction is not None:
        import airfoil.airfoil_model as am
        am.CD0_FRICTION_SHARE = args.friction
        fc.CONFIG["friction"] = args.friction
    if args.max_sweep is not None:
        import airfoil.airfoil_model as am
        am.MAX_OUTER_C4_SWEEP_DEG = args.max_sweep
        fc.CONFIG["max_sweep"] = args.max_sweep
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
