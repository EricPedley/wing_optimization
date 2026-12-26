"""The design explorer: every variable has a slider, and what it draws is the
wing the simulator's own mesh generator (sim.wing_mesh) draws."""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import airfoil.airfoil_model as am
from airfoil import play
from sim import wing_mesh

V5 = "airfoil/fpv/lipo680_hq65_abs_v5.json"


@pytest.fixture(scope="module")
def drawn():
    x, config = play.load(V5)
    # the module's own constants: the other tests pin older ones (conftest)
    keep = {m: play._constants(m) for m, _ in play._PRISTINE}
    pristine, play._PRISTINE = play._PRISTINE, [
        (m, dict(v, WINGLET=True) if m is am else v) for m, v in play._PRISTINE]
    yield play.Model(config).geometry(x)
    play._PRISTINE = pristine
    for m, values in keep.items():
        for k, v in values.items():
            setattr(m, k, v)
    jax.clear_caches()


def test_every_design_variable_has_one_slider_with_room_to_move():
    grouped = [n for _, names in play.GROUPS for n in names]
    assert sorted(grouped) == sorted(play.NAMES)
    assert all(hi > lo for lo, hi in (play.RANGES[n] for n in play.NAMES))


def test_the_loft_is_the_simulators(drawn):
    with open(os.path.join(play.ROOT, "sim/wings/fpv_lipo680_abs_v5.json")) as f:
        d = json.load(f)
    th, cb = wing_mesh._section_fns()
    n = play.N_CHORD
    w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    for band in (drawn["wing"][0], drawn["wing"][2]):       # full-chord sections
        for ring in band:
            up, lo = wing_mesh.station(d, ring[0, 1], w, th, cb)
            want = np.concatenate([up, lo[::-1]]) * [1, -1, 1]
            np.testing.assert_allclose(ring, want, atol=2e-6)
    # the elevon: its hinge ends where the simulator hinges it
    _, _, hinge = wing_mesh.build(d)
    first = drawn["elevon"][0]
    mid = 0.5 * (first[0] + first[-1])
    p = hinge["pointR"]
    np.testing.assert_allclose([mid[0] + d["cgX"], mid[1], d["cgZ"] - mid[2]],
                               [p["x"], p["y"], p["z"]], atol=2e-5)


def test_the_winglet_is_the_simulators(drawn, monkeypatch):
    # fpv_cruiser.sim_wing leaves the winglets out of its config, so give the
    # simulator's generator the stations sim.wing_variants would write
    monkeypatch.setattr(am, "WINGLET", True)
    pf = am.planform_of(am.unpack(jnp.asarray(play.load(V5)[0])))
    st = am.winglet_stations(pf)
    names = ("u", "y", "z", "le", "chord", "tc", "a1", "a2")
    d = {"winglet": {"stations": [
        {**{k: float(st[k][i]) for k in names}, "twistDeg": float(st["twist_deg"][i])}
        for i in range(len(st["u"]))]}}
    th, cb = wing_mesh._section_fns()
    w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, play.N_CHORD)))
    up, lo = wing_mesh.winglet_station(d, float(st["u"][-1]), w, th, cb)
    np.testing.assert_allclose(drawn["wing"][3][-1], np.concatenate([up, lo[::-1]]) * [1, -1, 1],
                               atol=2e-6)


def test_the_mesh_is_closed(drawn):
    v, t = play._loft(drawn["wing"][0])
    assert t.min() == 0 and t.max() == len(v) - 1
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


@pytest.mark.parametrize("stock", ["v5", "unswept"])
def test_the_servo_and_the_board_are_where_the_cad_puts_them(stock):
    from sim import wing_cad as wc
    from sim.components import DIR, SERVO_BOXES, bounds, read_stl
    path = f"airfoil/fpv/lipo680_hq65_abs_{stock}.json"
    x, config = play.load(path)
    keep = {m: play._constants(m) for m, _ in play._PRISTINE}
    try:
        play._apply(config)
        p = jnp.asarray(x)
        g = am.unpack(p)
        pf = am.planform_of(g)
        lay = am.hardware_layout(p)
        R, o = (np.asarray(v) for v in play.servo_place(g, pf, lay["servo"]))
        ends = np.array([g["elevon_inboard_y"], g["elevon_outboard_y"]], float)
        hx, hz = (np.asarray(v, float) for v in am.hinge_line_at(g, pf, ends))
        slack = float(am.direct_drive_bay_slack(g, pf, g["battery_station"], g["fc_station"],
                                                g["vtx_station"]))
        plus = np.asarray(am.fc_plus(lay["fc"]["x"]))
        plan = np.array(am.DD_COVER_PLAN) * 1e3
    finally:
        for m, values in keep.items():
            for k, v in values.items():
                setattr(m, k, v)
        jax.clear_caches()
    a = np.array([-(hx[1] - hx[0]), -(ends[1] - ends[0]), hz[1] - hz[0]])
    d = {"cgX": 0.0, "elevonInboardY": ends[0], "elevonOutboardY": ends[1],
         "hinge": {"pointR": {"x": -hx[0], "y": ends[0], "z": -hz[0]},
                   "axisR": {"x": a[0], "y": -a[1], "z": -a[2]}}}
    T = wc.dd_servo_T(d, {"servo": {"pitchDeg": lay["servo"]["pitchDeg"]}})
    right = np.array([1.0, -1.0, 1.0])                 # the view's right wing is +y
    for xs, ys in (SERVO_BOXES["body"], SERVO_BOXES["gearbox"]):
        for u in xs:
            for v in ys:
                np.testing.assert_allclose((o * 1e3 + R @ [u, v, 0.0]) * right,
                                           wc._servo_point(T, (u, v, 0.0)), atol=0.05)
    mid = o * 1e3 + R @ [0.5 * sum(SERVO_BOXES["body"][0]), -10.9, 0.0]
    np.testing.assert_allclose(
        mid, 1e3 * np.array([-lay["servo"]["x"], lay["servo"]["y"],
                             lay["servo"]["zFloor"] + 0.5 * am.SERVO_DEPTH]), atol=0.05)
    # the bay check's panel is the CAD's
    (cx0, cx1), (cy0, cy1) = wc.DD_COVER_XY
    axis = -4.0
    np.testing.assert_allclose(plan, [cx1 - axis, axis - cx0, -cy0])
    # the plus holds the whole board but the fillets where its arms meet
    lo, hi = bounds("fc")
    np.testing.assert_allclose(np.ptp(plus, axis=(0, 1)) * 1e3, (hi - lo)[:2] * 1e3, atol=0.1)
    q = np.abs(read_stl(os.path.join(DIR, "fc.stl")).reshape(-1, 3)[:, :2])
    assert (q.min(axis=1) <= 0.5 * am.FC_ARM_WIDTH + 1.1e-3).all()
    # the unswept design's servos sit in the battery bay (its file's note)
    assert (slack > 0.0) == (stock == "v5")


def test_convex_gap():
    box = lambda x, y: jnp.array([[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]])
    diamond = jnp.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]])
    assert float(am.convex_gap(box(0.0, 0.0), box(3.0, 0.5))) == pytest.approx(2.0)
    assert float(am.convex_gap(box(0.0, 0.0), box(0.75, 0.0))) == pytest.approx(-0.25)
    # beside a diamond's edge, inside its bounding box
    assert float(am.convex_gap(diamond, box(0.75, 0.75))) == pytest.approx(0.5 / np.sqrt(2.0))


@pytest.mark.parametrize("path", [V5, "airfoil/fpv/lipo680_hq65_abs_unswept_across.json", play.ACRO])
def test_every_constraint_is_explained(path):
    x, config = play.load(path)
    keep = {m: play._constants(m) for m, _ in play._PRISTINE}
    pristine, play._PRISTINE = play._PRISTINE, [
        (m, dict(v, WINGLET=True) if m is am else v) for m, v in play._PRISTINE]
    try:
        play._apply(config)
        keys = jax.eval_shape(lambda p: play.metrics(p, config is not None), jnp.asarray(x))["violations"]
        k = play.explain.limits(am, play.lateral, play.fc)
    finally:
        play._PRISTINE = pristine
        for m, values in keep.items():
            for n, v in values.items():
                setattr(m, n, v)
        jax.clear_caches()
    assert set(keys) <= set(play.explain.CONSTRAINTS)
    for key in play.explain.CONSTRAINTS:
        assert play.explain.group(key) in play.explain.GROUPS
        assert "{" not in play.explain.text(key, k) and play.explain.amount(key, 0.1, k)


def test_a_violation_reads_as_the_value_and_its_limit():
    k = {"MAX_HOVER_TRIM_DEG": 2.0, "MIN_TWR": 1.56}
    assert play.explain.amount("hover_trim", 0.8316, k) == "3.66\u00b0, limit 2\u00b0"
    assert play.explain.amount("twr", 0.1, k) == "1.40, needs 1.56"
    assert play.explain.amount("vtx_fit", 1.366, k) == "1.37 mm short"


def test_a_saved_design_loads_back_and_is_never_overwritten(tmp_path, monkeypatch):
    x0, config = play.load(V5)
    monkeypatch.setattr(play, "ROOT", str(tmp_path))
    shown = np.array([float(f"{v:.6g}") for v in x0])
    shown[0] = 0.32                                     # one slider moved
    x = play.unrounded(shown, x0)
    assert x[0] == 0.32 and (x[1:] == x0[1:]).all()
    config = play.with_options(config, ["across"])
    q = {"mass": 1.0, "violations": {"twr": 0.5, "vtx_fit": 0.0}}
    path = play.save_design(" wider span ", "why", x, config, q, V5)
    assert path == "airfoil/fpv/saved/wider_span.json" and play.design_files() == [path]
    back, back_config = play.load(path)
    assert (back == x).all() and back_config == config and play.note_of(path) == "why"
    with pytest.raises(ValueError, match="already"):
        play.save_design("wider span", "", x0, config, q, V5)
    for bad in ("", None, "../up", "a/b", ".hidden"):
        with pytest.raises(ValueError, match="name"):
            play.save_design(bad, "", x0, config, q, V5)
    path = play.save_design("acro", "", x0, None, q, play.ACRO)
    assert play.load(path)[1] is None
