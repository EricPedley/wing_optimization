"""C++ <-> Python equivalence test for the tailsitter aero model.

Builds a grid of aerospace-frame states (AoA +/-180 deg, sideslip, body
rates, elevon deflections, motor thrust), runs the C++ model via
`simitl-wing forces`, and compares against sim/wing_jax.py.

Run:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest sim/test_wing_equiv.py -q
or directly:
    uv run python -m sim.test_wing_equiv
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from sim import wing_config, wing_jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "SimITL", "build", "linux", "tools",
                    "simitl-wing", "simitl-wing")
AS_BUILT = os.path.join(ROOT, "sim", "as_built.json")


def make_grid():
    """Rows: u,v,w,p,q,r,dl,dr,Tl,Tr  (aero frame, deg for dl/dr, N thrust)."""
    rows = []
    # AoA sweep -180..180 at 6 m/s
    for a_deg in range(-180, 181, 10):
        a = np.deg2rad(a_deg)
        v = 6.0
        rows.append([v * np.cos(a), 0.0, v * np.sin(a), 0, 0, 0,
                     0, 0, 0, 0])
    # sideslip sweep
    for b_deg in range(-30, 31, 15):
        b = np.deg2rad(b_deg)
        rows.append([6.0, 6.0 * np.tan(b), 0.5, 0, 0, 0, 0, 0, 0, 0])
    # hover + climb/descent columns
    for w in (-8.0, -4.0, -1.0, 1.0, 4.0, 8.0):
        rows.append([0.05, 0.0, w, 0, 0, 0, 0, 0, 0.3, 0.3])
    # body rates
    for rate in (-6.0, -2.0, 2.0, 6.0):
        rows.append([4.0, 0.0, 0.4, rate, 0, 0, 0, 0, 0, 0])   # roll
        rows.append([4.0, 0.0, 0.4, 0, rate, 0, 0, 0, 0, 0])   # pitch
        rows.append([4.0, 0.0, 0.4, 0, 0, rate, 0, 0, 0, 0])   # yaw
        rows.append([0.0, 0.0, -3.0, rate, 0, 0, 0, 0, 0.4, 0.4])
    # elevon sweeps at cruise and in the slipstream
    for d in (-18, -10, -5, 0, 5, 10, 18):
        rows.append([6.0, 0.0, 0.4, 0, 0, 0, d, d, 0, 0])
        rows.append([6.0, 0.0, 0.4, 0, 0, 0, d, -d, 0, 0])
        rows.append([0.5, 0.0, 2.0, 0, 0, 0, d, d, 0.4, 0.4])
    # asymmetric thrust in hover-ish conditions
    for tl, tr in ((0.0, 0.0), (0.3, 0.1), (0.6, 0.2), (0.0, 0.5)):
        rows.append([0.1, 0.0, 3.0, 0, 0, 0, 5, -5, tl, tr])
    # a few random states
    rng = np.random.default_rng(7)
    for _ in range(40):
        a = rng.uniform(-np.pi, np.pi)
        b = rng.uniform(-0.5, 0.5)
        v = rng.uniform(0.1, 12.0)
        u = v * np.cos(a) * np.cos(b)
        vv = v * np.sin(b)
        w = v * np.sin(a) * np.cos(b)
        p, q, r = rng.uniform(-8, 8, 3)
        dl, dr = rng.uniform(-18, 18, 2)
        tl, tr = rng.uniform(0, 0.7, 2)
        rows.append([u, vv, w, p, q, r, dl, dr, tl, tr])
    return np.array(rows)


def run_cpp(grid, out_csv, wing=AS_BUILT):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        np.savetxt(f.name, grid, delimiter=",",
                   header="u,v,w,p,q,r,dl,dr,Tl,Tr", comments="")
        grid_path = f.name
    r = subprocess.run(
        [TOOL, "forces", "--wing", wing, "--grid", grid_path,
         "--out", out_csv],
        capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"simitl-wing failed: {r.stderr[-2000:]}")
    return np.loadtxt(out_csv, delimiter=",", skiprows=1)


def compare(grid, wing=AS_BUILT):
    model = wing_jax.load(wing)
    # a private file, not sim/forces_cpp.csv: the twisted and as-built
    # comparisons run concurrently under pytest -n
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        data = run_cpp(grid, os.path.join(d, "forces_cpp.csv"), wing)

    errs_f, errs_m = [], []
    worst = (0.0, None)
    for row_in, row_out in zip(grid, data):
        u, v, w, pr, q, rr, dl, dr, tl, tr = row_in
        F, M = wing_jax.forces(model, [u, v, w], [pr, q, rr],
                               dl, dr, (tr, tl))          # python takes (right, left)
        Fc, Mc = row_out[10:13], row_out[13:16]
        ef = np.linalg.norm(F - Fc)
        em = np.linalg.norm(M - Mc)
        errs_f.append(ef)
        errs_m.append(em)
        scale = max(np.linalg.norm(F), 1e-3)
        if ef / scale > worst[0]:
            worst = (ef / scale, (row_in, F, Fc))
    return np.array(errs_f), np.array(errs_m), worst, data


def twisted_wing(tmp_path, twist_deg=-4.0, twist_exp=2.0, camber_exp=1.5):
    """The as-built wing with geometric twist and nonlinear spanwise twist and
    camber blends (none of which the real aircraft has)."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    doc["twistTipDeg"] = twist_deg
    doc["twistExponent"] = twist_exp
    doc["camberBlendExponent"] = camber_exp
    path = tmp_path / "twisted.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_twisted(tmp_path):
    check(compare(make_grid(), twisted_wing(tmp_path)))


def test_twist_lowers_tip_incidence(tmp_path):
    """Washout unloads the tips: same alpha, less lift, less tip-borne roll
    from sideslip, and a nose-up pitch change (the tips are aft of the CG)."""
    m0 = wing_jax.load(AS_BUILT)
    m1 = wing_jax.load(twisted_wing(tmp_path))
    a = np.radians(5.0)
    v = 12.0 * np.array([np.cos(a), 0.0, np.sin(a)])
    F0, M0 = wing_jax.forces(m0, v, np.zeros(3), 0, 0, (0, 0))
    F1, M1 = wing_jax.forces(m1, v, np.zeros(3), 0, 0, (0, 0))
    assert -F1[2] < -F0[2], "washout should cut lift at a given alpha"
    assert M1[1] > M0[1], "unloading the aft tips should pitch the nose up"


def broken_wing(tmp_path, camber_exp=1.5):
    """The as-built wing with a break section: chord held near the root's
    out to 30% of the tapered span, then a fast taper on a less swept outer
    panel with its own camber and thickness."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    doc["camberBlendExponent"] = camber_exp
    rc, tc = doc["rootChord"], doc["tipChord"]
    doc["break"] = {
        "t": 0.3, "chord": tc + 0.85 * (rc - tc),
        "thicknessRatio": 0.5 * (doc["thicknessRatioRoot"] + doc["thicknessRatioTip"]) + 0.01,
        "a1": doc["camber"]["a1Root"] - 0.02,
        "leSweepOuterDeg": doc["leSweepDeg"] - 8.0,
        "quarterChordSweepOuterDeg": doc["quarterChordSweepDeg"] + 6.0}
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_break(tmp_path):
    check(compare(make_grid(), broken_wing(tmp_path)))


def sectioned_wing(tmp_path):
    """The broken wing with every section placed freely: incidence at root,
    break and tip, the break and tip lifted into a gull (inner dihedral, outer
    anhedral relative to it), and the CG raised off the root plane."""
    import json
    with open(broken_wing(tmp_path)) as f:
        doc = json.load(f)
    doc["twistRootDeg"] = 1.5
    doc["twistTipDeg"] = -3.0
    doc["twistExponent"] = 1.0
    doc["break"]["twistDeg"] = 2.5
    doc["break"]["z"] = 0.012
    doc["tipZ"] = 0.020
    doc["cgZ"] = 0.004
    doc["motorZ"] = -0.006
    path = tmp_path / "sectioned.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_sections(tmp_path):
    check(compare(make_grid(), sectioned_wing(tmp_path)))


def skewed_hinge_wing(tmp_path):
    """The sectioned wing with its hinge off a constant chord fraction: 62%
    at the elevon's inboard end, 80% at its outboard end, so the hinge is
    swept less than the chord lines and each strip's elevon is its own
    share of the chord."""
    import json
    with open(sectioned_wing(tmp_path)) as f:
        doc = json.load(f)
    doc["xHinge"] = 0.62
    doc["xHingeOuter"] = 0.80
    path = tmp_path / "skewed.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_skewed_hinge(tmp_path):
    check(compare(make_grid(), skewed_hinge_wing(tmp_path)))


def test_hinge_fraction_follows_line(tmp_path):
    """On a straight-tapered wing a hinge at one chord fraction is that
    fraction on every strip; a skewed one runs between its two ends."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    doc.pop("xHingeOuter", None)
    s = wing_jax.strips(wing_jax.wing_from_params(wing_config.Params(doc)))
    np.testing.assert_allclose(np.asarray(s["xh"]), doc["xHinge"], atol=1e-6)
    doc["xHinge"], doc["xHingeOuter"] = 0.6, 0.8
    s = wing_jax.strips(wing_jax.wing_from_params(wing_config.Params(doc)))
    on = (np.asarray(s["flap"]) > 0.99) & (np.asarray(s["y"]) > 0.0)
    xh = np.asarray(s["xh"])[on]
    assert xh.min() > 0.6 - 1e-6 and xh.max() < 0.8 + 1e-6
    assert np.all(np.diff(xh) > 0.0)


def rounded_tip_wing(tmp_path):
    """The sectioned wing with an outer panel swept 60 deg at the quarter
    chord -- a rounded, raked tip like the hand-built wing's -- which keeps
    its drag but fades out of the lift past the 45 deg cutoff."""
    import json
    with open(sectioned_wing(tmp_path)) as f:
        doc = json.load(f)
    doc["break"]["t"] = 0.8
    doc["break"]["quarterChordSweepOuterDeg"] = 60.0
    doc["break"]["leSweepOuterDeg"] = 65.0
    doc["aero"]["liftCutoffSweepDeg"] = 45.0
    path = tmp_path / "rounded.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_cutoff(tmp_path):
    check(compare(make_grid(), rounded_tip_wing(tmp_path)))


def finned_wing(tmp_path):
    """The as-built wing with a dorsal and a ventral fin of different size,
    aft of the CG (sim/wing_variants.py's fin variants), and a pair of
    ventral tip fins, not quite mirrored so a dropped y would show."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    doc["fins"] = {"top": {"x": -0.07, "z": -0.02, "area": 16e-4, "aspect": 1.0},
                   "bottom": {"x": -0.06, "z": 0.01, "area": 6e-4, "aspect": 0.5},
                   "tip_right": {"x": -0.09, "y": 0.12, "z": 0.012, "area": 5e-4, "aspect": 0.8},
                   "tip_left": {"x": -0.085, "y": -0.12, "z": 0.012, "area": 4e-4, "aspect": 0.8}}
    path = tmp_path / "finned.json"
    path.write_text(json.dumps(doc))
    return str(path)


def winglet_wing(tmp_path, cant_deg=100.0, toe_deg=-3.0):
    """The as-built wing with a blended winglet: a 12 mm radius arc turning
    the tip down by cant_deg (past vertical: the fin leans inboard), then a
    25 mm fin, tapering, swept, toed and cambered."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    semi = 0.5 * doc["span"]
    tip_le = np.tan(np.radians(doc.get("break", {}).get("leSweepOuterDeg", doc["leSweepDeg"]))) \
        * (semi - doc["rootHalfWidth"])
    c0, tc0 = doc["tipChord"], doc["thicknessRatioTip"]
    R, th, h = 0.012, np.radians(cant_deg), 0.025
    st, k = [], 4
    for j in range(k + 1):
        a = th * j / k
        st.append((R * a, semi + R * np.sin(a), doc.get("tipZ", 0.0) - R * (1 - np.cos(a))))
    u_b, y_b, z_b = st[-1]
    st.append((u_b + h, y_b + h * np.cos(th), z_b - h * np.sin(th)))
    L = st[-1][0]
    doc["winglet"] = {"numStrips": 7, "stations": {
        str(i): {"u": u, "y": y, "z": z, "le": tip_le + np.tan(np.radians(30.0)) * u,
                 "chord": c0 + (0.55 * c0 - c0) * u / L, "tc": tc0 + (0.09 - tc0) * u / L,
                 "a1": doc["camber"]["a1Tip"] * (1 - u / L) + 0.02 * u / L,
                 "a2": doc["camber"]["a2Tip"] * (1 - u / L),
                 "twistDeg": doc.get("twistTipDeg", 0.0) * (1 - u / L) + toe_deg * u / L}
        for i, (u, y, z) in enumerate(st)}}
    path = tmp_path / "winglet.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_winglet(tmp_path):
    check(compare(make_grid(), winglet_wing(tmp_path)))


def test_downward_winglet_rolls_into_sideslip(tmp_path):
    """Sliding right (v > 0) with the fin hanging below the wing: its side
    force is below the CG and rolls the wing right, against the swept wing's
    roll away from the slide; and it adds lift-curve area as a span
    extension would not take away (the lattice carries it)."""
    m0, m1 = wing_jax.load(AS_BUILT), wing_jax.load(winglet_wing(tmp_path, cant_deg=90.0, toe_deg=0.0))
    v = 10.0 * np.array([np.cos(0.08), np.sin(np.radians(10.0)), np.sin(0.08)])
    _, M0 = wing_jax.forces(m0, v, np.zeros(3), 0, 0)
    _, M1 = wing_jax.forces(m1, v, np.zeros(3), 0, 0)
    assert M0[0] < 0.0 and M1[0] > M0[0], (M0[0], M1[0])
    assert M1[2] > M0[2], (M0[2], M1[2])


def test_cpp_python_equivalence_fins(tmp_path):
    check(compare(make_grid(), finned_wing(tmp_path)))


def test_fin_weathervanes(tmp_path):
    """Sliding right (v > 0), a fin aft of the CG is pushed left, which yaws
    the nose right, into the wind; above the CG it also rolls left (the
    16 cm2 dorsal fin outweighs the 15 cm2 below)."""
    m0 = wing_jax.load(AS_BUILT)
    m1 = wing_jax.load(finned_wing(tmp_path))
    v = 10.0 * np.array([np.cos(0.08), np.sin(np.radians(10.0)), np.sin(0.08)])
    F0, M0 = wing_jax.forces(m0, v, np.zeros(3), 0, 0, (0, 0))
    F1, M1 = wing_jax.forces(m1, v, np.zeros(3), 0, 0, (0, 0))
    assert F1[1] < F0[1] - 1e-3, (F0[1], F1[1])
    assert M1[2] > M0[2] + 1e-4, (M0[2], M1[2])
    assert M1[0] < M0[0], (M0[0], M1[0])


def body_side_wing(tmp_path, cda=0.0025, x=-0.03, z=0.01):
    """The as-built wing with the airframe's sideways (cross-flow) drag, off the
    CG so the moments are exercised too."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    doc.setdefault("aero", {}).update(bodySideCdA=cda, bodySideX=x, bodySideZ=z)
    path = tmp_path / "body_side.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_body_side(tmp_path):
    check(compare(make_grid(), body_side_wing(tmp_path)))


def test_body_side_drag(tmp_path):
    """Sliding right (v > 0), the bluff side is pushed left by
    0.5 rho v_y^2 CdA; behind and below the CG that yaws the nose into the
    slide and rolls the wing right.  Flying straight it adds nothing."""
    m0, m1 = wing_jax.load(AS_BUILT), wing_jax.load(body_side_wing(tmp_path))
    v = 10.0 * np.array([np.cos(0.08), np.sin(np.radians(30.0)), np.sin(0.08)])
    F0, M0 = wing_jax.forces(m0, v, np.zeros(3), 0, 0, (0, 0))
    F1, M1 = wing_jax.forces(m1, v, np.zeros(3), 0, 0, (0, 0))
    dF = 0.5 * wing_jax.RHO * v[1] ** 2 * 0.0025
    assert abs((F0[1] - F1[1]) - dF) < 1e-6 * max(1.0, dF), (F0[1] - F1[1], dF)
    assert M1[2] > M0[2] and M1[0] > M0[0], (M0, M1)
    v0 = np.array([10.0, 0.0, 0.8])
    Fa, Ma = wing_jax.forces(m0, v0, np.zeros(3), 0, 0, (0, 0))
    Fb, Mb = wing_jax.forces(m1, v0, np.zeros(3), 0, 0, (0, 0))
    assert np.allclose(Fa, Fb) and np.allclose(Ma, Mb)


def test_ventral_tip_fins_roll_into_sideslip(tmp_path):
    """Sliding right (v > 0), fins below the CG are pushed left, which rolls
    the wing right: against the swept wing's own roll away from the slide,
    which is what downward tip fins are for (airfoil_model.tip_fin)."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    semi = 0.5 * doc["span"]
    doc["fins"] = {s_: {"x": -0.02, "y": sg * semi, "z": 0.012, "area": 8e-4, "aspect": 0.8}
                   for s_, sg in (("r", 1.0), ("l", -1.0))}
    path = tmp_path / "tipfins.json"
    path.write_text(json.dumps(doc))
    m0 = wing_jax.load(AS_BUILT)
    m1 = wing_jax.load(str(path))
    v = 10.0 * np.array([np.cos(0.08), np.sin(np.radians(10.0)), np.sin(0.08)])
    _, M0 = wing_jax.forces(m0, v, np.zeros(3), 0, 0, (0, 0))
    _, M1 = wing_jax.forces(m1, v, np.zeros(3), 0, 0, (0, 0))
    assert M0[0] < 0.0 and M1[0] > M0[0] + 1e-4, (M0[0], M1[0])
    assert M1[2] > M0[2], (M0[2], M1[2])


def test_dihedral_rolls_away_from_sideslip(tmp_path):
    """Sliding right (v > 0) on a wing with dihedral raises the right wing's
    angle of attack, so it rolls left: a negative roll moment that grows with
    the dihedral, beyond whatever sweep alone gives."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    m0 = wing_jax.load(AS_BUILT)
    semi_t = 0.5 * doc["span"] - doc["rootHalfWidth"]
    doc["break"] = {"t": 0.5, "z": 0.5 * semi_t * np.tan(np.radians(8.0))}
    doc["tipZ"] = semi_t * np.tan(np.radians(8.0))
    path = tmp_path / "dihedral.json"
    path.write_text(json.dumps(doc))
    m1 = wing_jax.load(str(path))
    v = 10.0 * np.array([np.cos(0.08), np.sin(np.radians(10.0)), np.sin(0.08)])
    _, M0 = wing_jax.forces(m0, v, np.zeros(3), 0, 0, (0, 0))
    _, M1 = wing_jax.forces(m1, v, np.zeros(3), 0, 0, (0, 0))
    assert M1[0] < M0[0] - 1e-4, (M0[0], M1[0])


def test_default_break_is_the_straight_wing(tmp_path):
    """A break placed on the root-to-tip line changes nothing."""
    import json
    with open(AS_BUILT) as f:
        doc = json.load(f)
    doc["break"] = {"t": 0.4}
    path = tmp_path / "on_line.json"
    path.write_text(json.dumps(doc))
    m0 = wing_jax.load(AS_BUILT)
    m1 = wing_jax.load(str(path))
    v = 12.0 * np.array([np.cos(0.1), 0.05, np.sin(0.1)])
    for el in ((0, 0), (10, -10)):
        F0, M0 = wing_jax.forces(m0, v, np.array([0.5, 0.2, 0.1]), *el, (1, 0.5))
        F1, M1 = wing_jax.forces(m1, v, np.array([0.5, 0.2, 0.1]), *el, (1, 0.5))
        assert np.allclose(F0, F1, atol=1e-12) and np.allclose(M0, M1, atol=1e-12)


def test_cpp_python_equivalence():
    check(compare(make_grid()))


def check(result):
    errs_f, errs_m, worst, _ = result

    f_tol = 1e-5   # N - implementations should be numerically identical
    m_tol = 1e-6   # N.m - f_tol at the ~0.1 m moment arms of this airframe
    max_f = errs_f.max()
    max_m = errs_m.max()
    if max_f > f_tol or max_m > m_tol:
        row, F, Fc = worst[1]
        raise AssertionError(
            f"max force err {max_f:.3e} N, moment err {max_m:.3e} N.m\n"
            f"worst state {row}\n  py {F}\n  cpp {Fc}")


if __name__ == "__main__":
    grid = make_grid()
    errs_f, errs_m, worst, data = compare(grid)
    print(f"{len(grid)} states")
    print(f"max |F| err: {errs_f.max():.3e} N   mean {errs_f.mean():.3e}")
    print(f"max |M| err: {errs_m.max():.3e} N.m mean {errs_m.mean():.3e}")
    row, F, Fc = worst[1]
    print("worst state:", row)
    print("  py :", F)
    print("  cpp:", Fc)


def thick_section_wing(tmp_path):
    """The sectioned wing with profile drag grown by thickness: a 20% root
    and the form factor on."""
    import json
    with open(sectioned_wing(tmp_path)) as f:
        doc = json.load(f)
    doc["thicknessRatioRoot"] = 0.20
    doc["aero"]["cd0FormFactor"] = 1.0
    doc["aero"]["cd0TcRef"] = 0.10
    path = tmp_path / "thick.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_cpp_python_equivalence_form_factor(tmp_path):
    check(compare(make_grid(), thick_section_wing(tmp_path)))


def test_form_factor_charges_thickness(tmp_path):
    """With the form factor on, the thick wing's drag at a cruise state goes
    up, and off it matches the plain constant-cd0 model."""
    import json
    path = thick_section_wing(tmp_path)
    with open(path) as f:
        doc = json.load(f)
    on = wing_jax.Model(wing_config.Params(doc))
    doc["aero"]["cd0FormFactor"] = 0.0
    off = wing_jax.Model(wing_config.Params(doc))
    state = (np.array([10.0, 0.0, 0.3]), np.zeros(3), 0.0, 0.0, (0.0, 0.0))
    d_on = -wing_jax.forces(on, *state)[0][0]
    d_off = -wing_jax.forces(off, *state)[0][0]
    assert d_on > 1.05 * d_off
    ref = 1.0 + 2.7 * 0.10 + 100.0 * 0.10 ** 4
    cd0 = on.params.cd0
    assert float(wing_jax.cd0_for(on.w, 0.10)) == pytest.approx(cd0)
    assert float(wing_jax.cd0_for(on.w, 0.20)) == pytest.approx(
        cd0 * (1.0 + 2.7 * 0.2 + 100 * 0.2 ** 4) / ref)


def test_friction_share_charges_sweep():
    """cd0_friction (off by default, as the C++ model): 0 is the model
    exactly; 1 puts all of cd0 on the whole surface velocity, which costs a
    swept panel what simple sweep theory had taken off it, about
    cd0 q S (1 - cos^3 lam - sin^3 lam / 2) per strip."""
    m = wing_jax.load(AS_BUILT)
    s = m.s
    v = np.array([12.0, 0.0, 0.6])
    drag = lambda w: -float(wing_jax.forces_moments(w, s, v, np.zeros(3), np.zeros(2))[0][0])
    d0 = drag(m.w)
    assert drag(dict(m.w, cd0_friction=0.0)) == pytest.approx(d0, rel=1e-9)
    d1 = drag(dict(m.w, cd0_friction=1.0))
    lam = np.asarray(s["lam"])
    q = 0.5 * wing_jax.RHO * float(np.dot(v, v))
    lost = 1.0 - np.cos(lam) ** 3 - 0.5 * np.abs(np.sin(lam)) ** 3
    want = float(np.sum(np.asarray(wing_jax.cd0_for(m.w, s["tc"])) * q
                        * np.asarray(s["chord"] * s["ds"]) * lost))
    assert want > 0.0
    assert d1 - d0 == pytest.approx(want, rel=0.15)
