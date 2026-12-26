"""The centreline bay and the hardware placement: the flight controller as
its own item, on the cell or beside it, and the CG and wire runs that follow
it."""

import json
import os

import jax.numpy as jnp
import numpy as np
import pytest

import airfoil.airfoil_model as am

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def built():
    with open(os.path.join(ROOT, "airfoil", "optimum.json")) as f:
        opt = json.load(f)
    return jnp.asarray(am.design_vector(dict(zip(opt["design_vars"], opt["x"]))))


def with_vars(p, **kw):
    for k, v in kw.items():
        p = p.at[am.DESIGN_VARS.index(k)].set(v)
    return p


def bay(p):
    """The bay as evaluate has it: the cell's edges and the lid included."""
    g = am.unpack(p)
    pf = am.planform_of(g)
    return am.bay_layout(g["root_chord"], g["root_thickness"], g["battery_station"],
                         g["fc_station"], g["camber_a1"], g["camber_a2"],
                         am.battery_edge_bounds(g["battery_station"], pf),
                         am.lid_ceiling(g["fc_station"], pf))


def test_the_loft_is_linear_in_every_field(built):
    """pf_at shares one panel lookup between its fields: each must still be
    its own jnp.interp, at the knots and held flat past the ends too."""
    pf = am.planform_of(am.unpack(built))
    u = jnp.concatenate([jnp.linspace(-0.1, 1.1, 61), jnp.asarray(pf.f)])
    i = lambda v: jnp.interp(u, pf.f, v)
    chord = i(pf.chord)
    want = (chord, i(pf.thick / pf.chord) * chord, i(pf.le), i(pf.a1), i(pf.a2),
            i(pf.z), i(pf.inc))
    for got, w in zip(am.pf_at(pf, u), want):
        np.testing.assert_allclose(got, w, rtol=1e-12, atol=1e-15)
    assert am.pf_at(pf, 0.5).chord.shape == ()


def test_the_flipped_board_clears_the_as_built_roof(built):
    """As built the board sat plug-up on the cell, and the lid it hung from
    broke the top skin at its corners.  Flipped, with the plug beside the
    cell, the stack is 1.7 mm shorter and the same section has room."""
    fc_built = 0.04180 / float(am.unpack(built)["root_chord"])
    b = bay(with_vars(built, fc_station=fc_built))
    assert float(b["stacked"]) == 1.0
    assert 0.0 < float(b["fc_slack"]) < 0.001
    # the cell alone has room to spare: it was the stack, not the cell, that
    # the old 11 mm "battery" stood in for
    assert float(b["battery_slack"]) > 0.001


def test_moving_the_board_off_the_cell_frees_the_root():
    """With the board on the cell the root has to hold 14 mm and its roof;
    with it beside the cell, 7 mm each.  A 14.5 mm root on a 200 mm chord
    cannot take the stack, but takes the cell forward and the board behind
    it."""
    on = am.bay_layout(0.20, 0.0145, 0.05, 0.20, 0.0, 0.0)
    off = am.bay_layout(0.20, 0.0145, 0.05, 0.50, 0.0, 0.0)
    assert float(on["stacked"]) == 1.0 and float(on["fc_slack"]) < 0.0
    assert float(off["stacked"]) < 1e-9 and float(off["fc_slack"]) > 0.0
    assert float(on["battery_slack"]) == float(off["battery_slack"]) > 0.0


def test_stacking_ramps_over_the_gap_and_the_gradient_points_off_the_cell(built):
    """Closer than FC_BATTERY_GAP the board is charged part of the stack,
    linearly, so the slack has a gradient that pushes the board clear instead
    of a step at the cell's edge."""
    g = am.unpack(built)
    c = float(g["root_chord"])
    edge = float(g["battery_station"]) + (am.BATTERY_LENGTH + 0.5 * am.FC_LENGTH) / c
    s = [float(bay(with_vars(built, fc_station=edge + f * am.FC_BATTERY_GAP / c))["stacked"])
         for f in (0.0, 0.5, 1.0)]
    assert s == pytest.approx([1.0, 0.5, 0.0], abs=1e-6)
    grad = jax_grad_fc_slack(with_vars(built, fc_station=edge + 0.5 * am.FC_BATTERY_GAP / c))
    assert grad > 0.0                     # aft, off the cell, is more room


def jax_grad_fc_slack(p):
    import jax
    i = am.DESIGN_VARS.index("fc_station")
    return float(jax.grad(lambda v: bay(p.at[i].set(v))["fc_slack"])(p[i]))


def test_the_board_moves_the_cg_and_the_wire_runs(built):
    """7 g at its own station: moving the board moves the CG by its share,
    and every harness starts from it."""
    g = am.unpack(built)
    c = float(g["root_chord"])
    fwd, aft = with_vars(built, fc_station=0.2), with_vars(built, fc_station=0.4)
    r0, r1 = am.evaluate(fwd), am.evaluate(aft)
    shift = float(r1["cg_station"] - r0["cg_station"])
    assert shift == pytest.approx(am.AVIONICS_MASS * 0.2 * c / float(r0["mass"]), rel=1e-6)
    # a forward board is nearer the motors, which sit near the leading edge
    assert float(r0["motor_wire"]) < float(r1["motor_wire"])


def test_heights_and_layout_agree(built):
    """The CAD's layout and the CG's heights are the same placement: the
    board's mass centre half its height above the floor the layout gives the
    CAD, and the cell's likewise."""
    p = with_vars(built, fc_station=0.72)        # aft of the cell, clear of it
    lay = am.hardware_layout(p)
    g = am.unpack(p)
    z = am.mass_heights(g["battery_station"], g["servo_chord_frac"], g["servo_span_frac"],
                        g["motor_y"], am.planform_of(g), g["fc_station"])
    assert float(z["avionics"]) == pytest.approx(lay["fc"]["zFloor"] + 0.5 * am.FC_HEIGHT)
    assert float(z["battery"]) == pytest.approx(lay["battery"]["zFloor"] + 0.5 * am.BATTERY_THICKNESS)
    assert float(z["servos"]) == pytest.approx(lay["servo"]["zFloor"] + 0.5 * am.SERVO_DEPTH)
    assert lay["fc"]["stacked"] == 0.0
    # off the cell the board stands on its own floor, not on the cell
    assert lay["fc"]["zFloor"] < lay["battery"]["zFloor"] + am.BATTERY_THICKNESS


def test_the_motor_mass_sits_behind_the_disk(built):
    """The standoff is the prop disk's distance ahead of the leading edge;
    the motor's mass is aft of the disk, on the mount face's side, and the
    boom ends at the face."""
    s = float(am.unpack(built)["motor_standoff"])
    assert -s < float(am.motor_station(s)) < float(am.motor_mount_station(s))
    assert float(am.motor_mount_station(s)) == pytest.approx(-(s - am.MOTOR_BODY_LENGTH))
    assert float(am.boom_length(s)) == pytest.approx(s - am.MOTOR_BODY_LENGTH)
    assert float(am.boom_length(0.5 * am.MOTOR_BODY_LENGTH)) == 0.0


def test_legacy_designs_keep_the_old_fixed_board_station():
    """A design saved before fc_station existed gets the station the model
    used to fix the avionics at."""
    p = am.design_vector({"span": 0.3})
    assert float(p[am.DESIGN_VARS.index("fc_station")]) == am.FC_STATION_DEFAULT


def test_the_board_arms_have_to_be_in_the_wing(built):
    """The arm tips reach 20 mm out; a board pushed to the nose of a swept
    wing has them in front of the leading edge there."""
    g = am.unpack(built)
    pf = am.planform_of(g)
    assert float(am.fc_edge_slack(float(g["fc_station"]), pf)) > 0.0
    assert float(am.fc_edge_slack(0.02, pf)) < 0.0
    assert float(am.constraints(with_vars(built, fc_station=0.02))["fc_width"]) > 0.0


def test_the_radial_screws_set_the_boom_on_a_straight_wing():
    """On an unswept leading edge the prop disk only needs its tip clearance
    and the bell a little more, but the mount's radial screws have to stay on
    the nacelle, ahead of the leading edge: that is what sets the boom."""
    straight = {"span": 0.40, "root_chord": 0.12, "break_frac": 0.5, "break_chord": 0.12,
                "break_le": 0.0, "tip_chord": 0.12, "tip_le": 0.0, "motor_frac": 0.4}
    g = am.unpack(jnp.asarray(am.design_vector(straight)))
    need = am.MOTOR_BODY_LENGTH + am.MOTOR_RADIAL_SCREW_AFT + am.MOTOR_RADIAL_SCREW_CLEARANCE
    assert float(g["motor_standoff"]) == pytest.approx(need, abs=1e-6)
    assert need > am.MOTOR_BODY_LENGTH - am.MOTOR_BELL_REAR + am.MOTOR_BELL_CLEARANCE
    assert need > am.PROP_TIP_CLEARANCE


def test_the_built_hinge_has_room_for_its_pivots(built):
    """The as-built hinge (the Onshape mate's line: 74% chord at the
    elevon's inboard end, 55% at its outboard end, its own elevon span)
    keeps the axis the pivot's 2.5 mm and a wall inside the wing all along,
    with under a millimetre to spare at the ends."""
    import json as _json
    with open(os.path.join(ROOT, "sim", "as_built.json")) as f:
        ab = _json.load(f)
    semi = 0.5 * float(am.unpack(built)["span"])
    q = with_vars(built, x_hinge=ab["xHinge"], x_hinge_out=ab["xHingeOuter"],
                  elevon_inboard_frac=ab["elevonInboardY"] / semi)
    r = am.evaluate(q)
    ends, span = (float(v) for v in r["hinge_cover"])
    assert am.HINGE_COVER <= ends < am.HINGE_COVER + 0.001
    assert span >= am.HINGE_COVER_SPAN
    assert float(am.constraints(q)["hinge_inside"]) == 0.0


def test_a_gull_break_inside_the_elevon_pushes_the_hinge_out(built):
    """On a flat, untwisted wing the straight hinge follows the camber line
    and its cover is the thinner end's half depth; lift the break and the
    sections there rise off the straight line between the elevon's ends,
    and the axis runs out of the wing."""
    g = am.unpack(built)
    semi = 0.5 * float(g["span"])
    flat = with_vars(built, break_frac=0.6, break_z=0.0, tip_z=0.0)
    gull = with_vars(flat, break_z=0.012)
    c_flat = float(am.evaluate(flat)["hinge_cover"][1])
    c_gull = float(am.evaluate(gull)["hinge_cover"][1])
    assert c_gull < c_flat - 0.005
    assert float(am.constraints(gull)["hinge_inside"]) > 0.0


def test_a_cell_wider_than_the_root_strip_rests_on_its_edges(built):
    """With a narrow root strip and a swept inner panel, the cell's side
    edges lie in a section whose leading edge has stepped aft, so near the
    cell's front its belly is higher than the root's.  The cell has to rest
    on it there -- its corners came through the skin when it was seated on
    the root section alone -- and nowhere be below either belly."""
    tip_le = np.tan(np.radians(50.0)) * (0.5 * float(am.unpack(built)["span"]) - 0.005)
    p = with_vars(built, root_width=0.010, break_le=0.4 * tip_le, tip_le=tip_le,
                  break_frac=0.4, battery_station=0.02)
    g = am.unpack(p)
    pf = am.planform_of(g)
    root = am.pf_at(pf, 0.0)
    plain = am.bay_layout(root.chord, root.thick, g["battery_station"], g["fc_station"],
                          root.a1, root.a2)
    edge = am.battery_edge_bounds(g["battery_station"], pf)
    seated = am.bay_layout(root.chord, root.thick, g["battery_station"], g["fc_station"],
                           root.a1, root.a2, edge)
    assert float(edge[0]) > float(plain["battery_floor"])        # the edge's belly binds
    assert float(seated["battery_floor"]) == pytest.approx(float(edge[0]))
    assert float(seated["battery_slack"]) < float(plain["battery_slack"])
    # and the layout the CAD gets is seated the same way
    lay = am.hardware_layout(p)
    z_mid = float(am.section_height(root, g["battery_station"] + 0.5 * am.BATTERY_LENGTH / root.chord))
    assert lay["battery"]["zFloor"] == pytest.approx(z_mid + float(edge[0]))


def test_the_lid_has_to_be_under_the_skin_all_over_its_arms(built):
    """The lid the board hangs from is a 41 mm plus, out into thinner
    section than the board's core on the centreline: the roof over its
    arms' tips, not over the core, is what binds."""
    g = am.unpack(built)
    pf = am.planform_of(g)
    fc_built = 0.04180 / float(g["root_chord"])
    root = am.pf_at(pf, 0.0)
    lid = float(am.lid_ceiling(fc_built, pf))
    _, core = am.surfaces_over(root.chord, root.thick,
                               fc_built - 0.5 * am.FC_LENGTH / root.chord,
                               fc_built + 0.5 * am.FC_LENGTH / root.chord, root.a1, root.a2)
    assert lid < float(core) - 0.0005
    with_lid = am.bay_layout(root.chord, root.thick, g["battery_station"], fc_built,
                             root.a1, root.a2, lid=lid)
    without = am.bay_layout(root.chord, root.thick, g["battery_station"], fc_built,
                            root.a1, root.a2)
    assert float(with_lid["fc_slack"]) < float(without["fc_slack"])


def test_the_motor_mount_stands_ahead_of_the_leading_edge():
    """The radial screws' heads stay on the nacelle, clear of the wing's nose
    across the nacelle's width, whatever the wing does at the motor."""
    import json
    with open(os.path.join(os.path.dirname(__file__), "pod_thin.json")) as f:
        d = json.load(f)
    g = am.unpack(jnp.asarray(am.design_vector(dict(zip(d["design_vars"], d["points"][0]["x"])))))
    pf = am.planform_of(g)
    semi, y = 0.5 * float(g["span"]), float(g["motor_y"])
    reach = 0.5 * am.BOOM_DIAMETER
    le = [float(am.pf_le_point(pf, (y + dy) / semi)[0]) for dy in (-reach, 0.0, reach)]
    face = float(am.pf_le_point(pf, y / semi)[0]) + float(am.motor_mount_station(g["motor_standoff"]))
    assert min(le) - (face + am.MOTOR_RADIAL_SCREW_AFT) >= am.MOTOR_RADIAL_SCREW_CLEARANCE - 1e-6


def test_a_gps_over_the_board_needs_its_stack_under_the_roof(built, monkeypatch):
    """GPS_ON_FC: the GPS stands on the lid's underside, so the lid's ceiling
    comes down to the roof over the GPS's square less the GPS's stack (less
    the lid's own thickness), and the board's slack with it.  A taller GPS
    takes that much more."""
    g = am.unpack(built)
    pf = am.planform_of(g)
    free = float(am.lid_ceiling(g["fc_station"], pf))
    gps = dict(dx=0.0, side=0.0156, stack=0.0071)
    monkeypatch.setattr(am, "GPS_ON_FC", gps)
    with_gps = float(am.lid_ceiling(g["fc_station"], pf))
    assert with_gps < free
    monkeypatch.setattr(am, "GPS_ON_FC", dict(gps, stack=0.0081))
    assert float(am.lid_ceiling(g["fc_station"], pf)) == pytest.approx(with_gps - 0.001, abs=1e-9)


def test_a_belly_gps_needs_depth_behind_the_bay(built, monkeypatch):
    """GPS_BELLY (the FPV cruiser's GPS behind the bay, wing_cad._gps_spot):
    off by default, so no constraint; on, it is checked where the section
    thins behind the bay, so a taller module takes that much more, and a bay
    pushed aft takes the recess off the trailing edge."""
    assert "gps_belly_fit" not in am.constraints(built)
    monkeypatch.setattr(am, "GPS_BELLY", am.GPS_BELLY_FPV)
    g = am.unpack(built)
    pf = am.planform_of(g)
    s = float(am.gps_belly_slack(pf, g["battery_station"], g["fc_station"]))
    tall = dict(am.GPS_BELLY_FPV, size=(0.015, 0.015, 0.005))
    monkeypatch.setattr(am, "GPS_BELLY", tall)
    assert float(am.gps_belly_slack(pf, g["battery_station"], g["fc_station"])) == \
        pytest.approx(s - 0.001, abs=1e-9)
    monkeypatch.setattr(am, "GPS_BELLY", am.GPS_BELLY_FPV)
    aft = with_vars(built, battery_station=0.9, fc_station=0.95)
    assert float(am.constraints(aft)["gps_belly_fit"]) > 0.0
