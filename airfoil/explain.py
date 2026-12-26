"""What each design constraint checks and why, in plain words, for the design
explorer (airfoil.play).  Limits are filled in from the model's constants
(limits()), so the text follows them."""

import numbers

GROUPS = ("Mission", "Control and trim", "Stall", "Stability", "Shape and model limits",
          "Propellers", "Battery, boards and wiring", "Elevon, hinge and servos")


# How a violation (a constraint's value) reads.  Most are a fraction of the
# limit missed; the packaging ones are mm.
def _mm(v, k):
    return f"{v:.2f} mm short"


def _share(what):
    return lambda v, k: f"{100.0 * v:.1f}% {what}"


def _over(limit, unit="", scale=1.0, fmt=".3g"):
    """A ceiling: the value it reached, and the limit."""
    return lambda v, k: (f"{format(k[limit] * scale * (1.0 + v), fmt)}{unit}, "
                         f"limit {format(k[limit] * scale, fmt)}{unit}")


def _under(limit, unit="", scale=1.0, fmt=".3g"):
    """A floor, likewise."""
    return lambda v, k: (f"{format(k[limit] * scale * (1.0 - v), fmt)}{unit}, "
                         f"needs {format(k[limit] * scale, fmt)}{unit}")


def _times(scale, text):
    return lambda v, k: f"{scale * v:.3g}{text}"


# key: (title, group, how a violation reads, explanation)
CONSTRAINTS = {
    # --- the mission
    "no_feasible_speed": ("Can cover the distance", "Mission", _share("short at its best speed"),
        "There has to be at least one level cruise speed where the battery's usable energy lasts "
        "{km:g} km, the motors can still overcome the drag as the battery runs down, and the "
        "elevons can trim. If none works, there is no 10 km time to report."),
    "twr": ("Thrust to weight", "Mission", _under("MIN_TWR", fmt=".2f"),
        "Full static thrust must be at least {MIN_TWR:g} times the weight. It hovers on its "
        "props, so this is what's left to climb, stop a fall and correct its attitude."),
    # --- control and trim
    "fast_trim": ("Trim at cruise speed", "Control and trim", _over("MAX_TRIM_DEFLECTION", "\u00b0"),
        "The elevon angle needed to hold level flight at the chosen cruise speed must stay within "
        "{MAX_TRIM_DEFLECTION:g}\u00b0. A surface held far over adds drag and leaves less travel for "
        "control."),
    "trim_deflection": ("Trim in slow cruise", "Control and trim",
        _over("MAX_TRIM_DEFLECTION", "\u00b0"),
        "The same {MAX_TRIM_DEFLECTION:g}\u00b0 trim limit at the model's slower reference cruise. It "
        "depends on how far the centre of gravity is from the aerodynamic centre, and on camber "
        "and twist."),
    "hover_trim": ("Trim in hover", "Control and trim", _over("MAX_HOVER_TRIM_DEG", "\u00b0"),
        "The elevon angle needed to stop it pitching in a still-air hover must stay within "
        "{MAX_HOVER_TRIM_DEG:g}\u00b0. It comes from the thrust line passing above or below the centre "
        "of gravity, plus the prop wash over a cambered or twisted wing. The motors' height "
        "(motor_dz) acts on it directly, and a millimetre matters."),
    "deflection_authority": ("Enough elevon to hover", "Control and trim",
        _share("less elevon travel than it needs"),
        "The elevons must have the travel to turn it at {MIN_ALPHA_PITCH_HOVER:g} rad/s\u00b2 in pitch "
        "and {MIN_ALPHA_ROLL_HOVER:g} rad/s\u00b2 in roll while hovering, where only the prop wash blows "
        "over them. Travel already used for cruise trim, or that the servo is too weak to "
        "reach, doesn't count."),
    "deflection_reachable": ("Elevons big enough to hover", "Control and trim",
        _over("FLAP_STALL_DEG", "\u00b0"),
        "The elevon angle that hover control calls for must be under {FLAP_STALL_DEG:g}\u00b0. Past that "
        "the flow separates and extra angle does little, so needing more means the elevons are "
        "too small or too far out of the prop wash."),
    "full_throw": ("Full elevon travel", "Control and trim", _under("ELEVON_THROW_DEG", "\u00b0", fmt=".1f"),
        "The elevons must have {ELEVON_THROW_DEG:g}\u00b0 left after cruise trim, because the "
        "sideslip check counts on that much. Travel can be used up by trim, cut short by the "
        "linkage, or limited by servo strength. With the servos on the hinge the travel is "
        "exactly {DD_THROW_DEG:g}\u00b0, so any cruise trim at all shows up here as a small violation."),
    "alpha_yaw_cruise": ("Yaw control", "Control and trim",
        _under("MIN_ALPHA_YAW_CRUISE", " rad/s\u00b2"),
        "Speeding one motor up and the other down must yaw it at {MIN_ALPHA_YAW_CRUISE:g} rad/s\u00b2 "
        "or more. With no rudder this is its only yaw control. Motors further apart help."),
    "elevon_yaw": ("Elevon yaw", "Control and trim", _share("over the limit"),
        "Meant to stop the elevons yawing the wing the wrong way in a roll. It is switched off "
        "in the model, so it always passes."),
    # --- stall
    "stall_break": ("Nose drops at the stall", "Stall", _times(5.0, "% of the mean chord too far aft"),
        "The part of the wing that stalls first must be ahead of the centre of gravity. Losing "
        "lift there drops the nose and it recovers by itself; losing it behind pitches the nose "
        "up into a deeper stall. A swept wing's tips are aft, so stalling at the tips first fails this."),
    "outer_stall": ("Tips stall last", "Stall", _under("OUTER_STALL_MARGIN", "\u00b0", fmt=".2f"),
        "When the first part of the wing stalls, the outer third of the span must still have "
        "{OUTER_STALL_MARGIN:g}\u00b0 of angle of attack in hand. That's where the elevons are, so a tip "
        "stall takes roll control with it. Twisting the tips nose-down helps."),
    "roll_margin_sideslip": ("Roll control in a sideslip", "Stall", _share("short of the roll needed"),
        "At the edge of the stall, with the wind {DESIGN_SIDESLIP_DEG:g}\u00b0 from one side, the elevons "
        "must out-roll the airframe with {roll_margin_pct:g}% to spare. This is the case that "
        "flips a wing on its back in a gust."),
    "tip_camber_floor": ("Tip not cambered upside down", "Stall",
        _times(0.02, " of negative camber (tip_camber_a1)"),
        "The tip section may be flat but not curved the wrong way up. The optimizer once used "
        "upside-down tips that push downwards as a loophole."),
    "washout": ("Tip less cambered than the root", "Stall", _under("MIN_WASHOUT", "", fmt=".4f"),
        "The tip must have a little less camber than the root so that the root stalls first. "
        "Used only when the detailed stall checks are off."),
    # --- stability
    "closed_loop_rate": ("Pitch settles, slow cruise", "Stability",
        _under("CL_MIN_POLE_RATE", " /s"),
        "With the flight controller correcting pitch through a servo that lags, disturbances at "
        "slow cruise must die away at {CL_MIN_POLE_RATE:g} per second or faster. The bare "
        "airframe may be unstable (a negative static margin) so long as the elevons can catch it."),
    "closed_loop_damping": ("Pitch doesn't oscillate, slow cruise", "Stability",
        _under("CL_MIN_ZETA", ""),
        "In the same pitch loop, any wobble must have a damping ratio of at least "
        "{CL_MIN_ZETA:g}. Low damping means the servo's lag has the controller chasing its own "
        "corrections."),
    "closed_loop_lateral": ("Roll and yaw settle, slow cruise", "Stability",
        _under("CL_LAT_MIN_RATE", " /s", fmt=".3f"),
        "With the flight controller on, coupled roll and yaw motions (Dutch roll, and the slow "
        "spiral) must die away at {CL_LAT_MIN_RATE:g} per second or faster at slow cruise. "
        "Sweep, dihedral and winglets drive it."),
    "fast_pitch_poles": ("Pitch settles, at speed", "Stability", _under("CL_MIN_POLE_RATE", " /s"),
        "The pitch check again at the chosen cruise speed, flying straight and with 10\u00b0 of "
        "sideslip either way. An unstable wing diverges faster the faster it flies, so passing "
        "when slow isn't enough."),
    "fast_lateral_poles": ("Roll and yaw settle, at speed", "Stability",
        _under("CL_LAT_MIN_RATE", " /s", fmt=".3f"),
        "The roll and yaw check again at the chosen cruise speed, flying straight and with 10\u00b0 "
        "of sideslip either way."),
    "env_pitch": ("Pitch across the flight envelope", "Stability", _over("ENV_PITCH_MASS_REF"),
        "Adds up how unstable pitch is, with the controller on, over the speeds and angles seen "
        "in flight logs, weighted by the time spent at each. It must be no worse than "
        "{ENV_PITCH_MASS_REF:g}, about what the wing that has flown scores. Acro designs only."),
    "env_lateral": ("Roll and yaw across the flight envelope", "Stability", _over("ENV_LAT_MASS_REF"),
        "The same sum for roll and yaw, no worse than {ENV_LAT_MASS_REF:g}. Acro designs only."),
    # --- shape
    "aspect_ratio": ("Aspect ratio", "Shape and model limits", _under("MIN_ASPECT_RATIO"),
        "Span\u00b2 over area must be at least {MIN_ASPECT_RATIO:g}. Stubbier wings fly on edge "
        "vortices the model doesn't have, so its numbers couldn't be trusted."),
    "re_tip": ("Tip Reynolds number", "Shape and model limits", _under("MIN_RE_TIP", "", fmt=",.0f"),
        "The Reynolds number at the tip, at stall speed, must be at least {MIN_RE_TIP:,.0f}. Below "
        "that a tip this small and slow is outside the airfoil data. A longer tip chord helps."),
    "lift_free_span": ("Not too much steep sweep", "Shape and model limits",
        _over("MAX_FADED_SPAN", "%", 100.0),
        "Panels swept past about {MAX_PANEL_SWEEP_DEG:g}\u00b0 are counted as fairings that make no lift. "
        "They may take up at most {faded_pct:g}% of the span; more than that is a delta wing, "
        "which the model can't describe."),
    "min_thickness_ratio": ("Not too thin", "Shape and model limits",
        _under("MIN_THICKNESS_RATIO", "%", 100.0),
        "Every section must be at least {min_tc_pct:g}% as thick as its chord. Thinner sections stall "
        "abruptly."),
    "max_thickness_ratio": ("Not too thick", "Shape and model limits",
        _over("MAX_THICKNESS_RATIO", "%", 100.0),
        "From the break outward, sections may be at most {max_tc_pct:g}% as thick as their chord. "
        "The centre may be thicker, to hold the hardware."),
    "print_bed": ("Fits the print bed", "Shape and model limits", _over("MAX_CHORD", " mm", 1e3, ".0f"),
        "From the foremost point of the wing to the aftmost must be at most {max_chord_mm:g} mm, so "
        "each half prints flat."),
    "winglet_thickness": ("Winglet tip printable", "Shape and model limits", _mm,
        "The winglet's tip must be at least {winglet_mm:.2g} mm thick, enough for two printed walls "
        "with a web between them."),
    "winglet_span": ("Winglets fit the print bed", "Shape and model limits", _mm,
        "Winglets that lean outward count as span, and each half may reach at most "
        "{half_span_mm:g} mm out."),
    "outer_sweep": ("Outer wing nearly unswept", "Shape and model limits", _times(5.0, "\u00b0 too much sweep"),
        "Only for designs searched as unswept: the outer panel may sweep back at most "
        "{max_sweep:g}\u00b0."),
    "pod_width": ("Swept centre not too wide", "Shape and model limits",
        _times(5.0, "% of the half span too wide"),
        "Only for designs searched as unswept: the centre section, which may be swept, can take "
        "up at most {pod_pct:g}% of the half span."),
    # --- props
    "prop_clearance": ("Prop ahead of the wing", "Propellers", _mm,
        "Each prop must spin at least {tip_clear_mm:g} mm ahead of the leading edge at its motor."),
    "prop_disk": ("Prop misses the inner wing", "Propellers", _mm,
        "On a swept wing the leading edge inboard of the motor is further forward and can cross "
        "the plane of the prop. The blades must miss it by {disk_mm:g} mm."),
    "prop_separation": ("Props miss each other", "Propellers", _share("too close to the centreline"),
        "The two props must pass at least {tip_clear_mm:g} mm apart at the centreline. Move the "
        "motors out if they don't."),
    # --- the bay
    "packaging": ("Battery and board fit the middle", "Battery, boards and wiring", _mm,
        "On the centreline, the battery and the flight controller (stacked where they overlap) must "
        "fit between the skins with a printed roof over them, and the battery must end before the "
        "trailing edge. Also covers the least root thickness, {min_root_mm:g} mm, and the servos "
        "being clear of the battery. The number is the tightest of these."),
    "battery_width": ("Battery fits at its edges", "Battery, boards and wiring", _mm,
        "The wing thins and sweeps back away from the centre, so the battery must also fit out at "
        "its side edges. Turning it across the span makes this much harder."),
    "fc_width": ("Board's arms fit", "Battery, boards and wiring", _mm,
        "The flight controller is a plus shape. The tips of its side arms, {arm_mm:.3g} mm out, and "
        "the plate trimmed to them must still be inside the wing."),
    "vtx_fit": ("Video transmitter fits", "Battery, boards and wiring", _mm,
        "The transmitter must fit under the skin, in the middle and at its edges, and stay clear "
        "of the flight controller's arms and the camera's swing. The number adds up every way it "
        "falls short."),
    "gps_belly_fit": ("GPS fits behind the battery", "Battery, boards and wiring", _mm,
        "The GPS sits in the belly behind the battery bay and the flight controller, and the wing "
        "must still be deep enough there. Moving the battery or the board forward, or a longer or "
        "thicker root, makes room."),
    "motor_reach": ("Motor wires reach", "Battery, boards and wiring", _share("too long"),
        "The routed run from the flight controller to each motor must be no longer than the "
        "motor's leads."),
    "battery_reach": ("Battery lead reaches", "Battery, boards and wiring",
        _over("BATTERY_LEAD_REACH", " mm", 1e3, ".1f"),
        "The gap from the battery's lead to its pads on the flight controller must be at most "
        "{battery_lead_mm:g} mm. With the battery across the span the model still measures from "
        "the wrong end, so don't trust it there."),
    "servo_reach": ("Servo wires reach", "Battery, boards and wiring",
        _over("MAX_SERVO_WIRE", " mm", 1e3, ".1f"),
        "The straight line from the flight controller to each servo must be at most "
        "{servo_wire_mm:g} mm, the length of the leads."),
    # --- elevon
    "elevon_chord": ("Elevon deep enough to build", "Elevon, hinge and servos",
        _under("MIN_ELEVON_CHORD", " mm", 1e3, ".1f"),
        "At its narrower end the elevon must be at least {elevon_mm:g} mm from hinge to trailing "
        "edge, to fit the hinge and its drive."),
    "elevon_outside_pod": ("Elevon starts on the wing", "Elevon, hinge and servos", _mm,
        "The elevon must start outboard of the centre section, and of the inner panel too when "
        "that is swept so steeply it counts as a fairing."),
    "elevon_end_clear": ("Elevon can swing free", "Elevon, hinge and servos", _mm,
        "The elevon's inner end is cut square to the hinge. On a swept hinge that cut heads toward "
        "the centreline and must leave through the trailing edge before it gets there, or the two "
        "elevons would overlap."),
    "hinge_inside": ("Hinge stays inside the wing", "Elevon, hinge and servos", _mm,
        "The hinge is a straight rod line. It must stay {hinge_end_mm:g} mm inside both skins at the "
        "elevon's ends, for the pivots, and {hinge_mid_mm:g} mm in between. Twist, dihedral and camber "
        "bend the wing away from it."),
    "servo_force": ("Servo strong enough", "Elevon, hinge and servos", _share("over what the servo can give"),
        "The air load on the elevon must be within the servo's stall strength, divided by "
        "{SERVO_FORCE_MARGIN:g} for safety because the load estimate is rough. The load grows with "
        "the square of the elevon's chord."),
    "direct_drive_fit": ("Hinge servo fits between the skins", "Elevon, hinge and servos", _mm,
        "With the servos on the hinge: each servo lies along the hinge line just inboard of its "
        "elevon, turned with it, and must be covered by the skin above and its panel below. Often "
        "what sets the wing's thickness there."),
    "direct_drive_bay": ("Hinge servo clears the centre bay", "Elevon, hinge and servos", _mm,
        "With the servos on the hinge: each servo's belly panel must be {bay_wall_mm:g} mm clear of the "
        "battery bay, the flight controller's plus and the video transmitter, seen from above. "
        "Moving the elevon's inner end outboard moves the servo with it."),
    "servo_width": ("Servo fits across its width", "Elevon, hinge and servos", _mm,
        "With a linkage: the wing must be deep enough for the servo at its inner and outer edges, "
        "not just its middle."),
    "servo_inboard_of_elevon": ("Servo not inside the elevon's inner end", "Elevon, hinge and servos",
        _share("too far inboard"),
        "With a linkage: the servo's inner edge must be outboard of the elevon's inner end, so the "
        "pushrod runs straight back to its horn."),
    "servo_outboard_of_elevon": ("Servo not past the elevon's outer end", "Elevon, hinge and servos",
        _share("too far outboard"),
        "With a linkage: the servo's outer edge must be inboard of the elevon's outer end."),
    "servo_rail_depth": ("Servo arm inside the wing", "Elevon, hinge and servos",
        _share("over the depth available"),
        "With a linkage: the height of the servo's slider from the hinge line (servo_height) must "
        "be within half the depth available at the servo."),
    "horn_reach": ("Horn clears the elevon's nose", "Elevon, hinge and servos", _mm,
        "With a linkage: the control horn (flap_y_mm) must be long enough for the pushrod to miss "
        "the elevon's rounded nose. A thicker wing at the hinge needs a longer horn, which gives "
        "less travel."),
    "linkage_closes": ("Linkage fits together", "Elevon, hinge and servos", _times(1.0, " (a score; 0 passes)"),
        "With a linkage: the pushrod must be able to connect servo and horn over the whole "
        "stroke. Always passes with the servos on the hinge."),
    "linkage_valid": ("Linkage works over its whole stroke", "Elevon, hinge and servos",
        _share("of the stroke doesn't work"),
        "With a linkage: every point of the servo's stroke must give a real elevon angle. Always "
        "passes with the servos on the hinge."),
    "linkage_dead": ("Linkage has no dead spot", "Elevon, hinge and servos",
        _times(1.0, " (a score; 0 passes)"),
        "With a linkage: the elevon must keep moving as the servo does. Near a dead spot it looks "
        "strong only because it has stopped moving. Always passes with the servos on the hinge."),
}


def limits(am, lateral, fc):
    """The constants the text and the amounts use, as set now."""
    k = {}
    for module in (fc, lateral, am):
        k.update({n: float(v) for n, v in vars(module).items()
                  if n.isupper() and isinstance(v, numbers.Number)})
    mm = {"max_chord_mm": "MAX_CHORD", "tip_clear_mm": "PROP_TIP_CLEARANCE", "disk_mm": "PROP_DISK_MARGIN",
          "min_root_mm": "MIN_ROOT_THICKNESS", "battery_lead_mm": "BATTERY_LEAD_REACH",
          "servo_wire_mm": "MAX_SERVO_WIRE", "elevon_mm": "MIN_ELEVON_CHORD",
          "hinge_end_mm": "HINGE_COVER", "hinge_mid_mm": "HINGE_COVER_SPAN",
          "bay_wall_mm": "DD_BAY_WALL", "winglet_mm": "WINGLET_MIN_THICKNESS"}
    k.update({a: 1e3 * k[b] for a, b in mm.items()})
    pct = {"min_tc_pct": "MIN_THICKNESS_RATIO", "max_tc_pct": "MAX_THICKNESS_RATIO",
           "faded_pct": "MAX_FADED_SPAN", "pod_pct": "MAX_POD_FRAC", "roll_margin_pct": "ROLL_MARGIN"}
    k.update({a: 100.0 * k[b] for a, b in pct.items()})
    k.update(km=k["DISTANCE"] / 1e3, half_span_mm=500.0 * k["MAX_SPAN"], arm_mm=500.0 * k["FC_ARM_SPAN"],
             max_sweep=am.MAX_OUTER_C4_SWEEP_DEG or 0.0)
    return k


def title(key):
    return CONSTRAINTS[key][0] if key in CONSTRAINTS else key


def group(key):
    return CONSTRAINTS[key][1] if key in CONSTRAINTS else "Other"


def amount(key, value, k):
    """How far from met it is, in words."""
    if value != value:
        return "not a number: the model broke down here"
    return CONSTRAINTS[key][2](value, k) if key in CONSTRAINTS else f"{value:.3g}"


def text(key, k):
    return (CONSTRAINTS[key][3].format_map(k) if key in CONSTRAINTS
            else "No explanation written yet (airfoil/explain.py).")
