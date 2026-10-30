"""Cross-check the strip model against AeroSandbox on a sim wing config.

    uv run python -m sim.asb_check sim/as_built.json sim/wings/notch_wing.json ...

The strip model (sim/wing_model.py, and its JAX and C++ twins) is sweep
theory on independent strips with a planar Prandtl lifting line on top.  It
cannot see what the wake vortices of a cranked, swept, notched or podded
planform do to each other.  This flies the same wing -- the same sections,
from airfoil_model.thickness_at / camber_line, the same leading edges,
heights and incidences -- through two AeroSandbox solvers:

  VLM   vortex lattice (inviscid; the full horseshoe wake, so the panels'
        interaction, sweep and tip effects are computed rather than assumed)
  LL    AeroSandbox's lifting line with NeuralFoil section polars (viscous,
        low-Re drag and section stall)

and prints the stability numbers the airframe is judged on: lift slope,
zero-lift angle, neutral point (as static margin about the config's CG),
roll and yaw from sideslip, and drag at a cruise lift coefficient.

Elevons neutral, props off, no body rates.  Geometry frame (AeroSandbox's):
x aft from the root leading edge, y right, z up; moments about the CG.
"""

import json
import sys

import numpy as np

from sim import wing_model as wm

V = 12.0
ALPHAS = np.arange(-4.0, 12.1, 2.0)
BETA = 10.0
CL_CRUISE = 0.3


def _airfoil(tc, a1, a2, n=61):
    """Our section as AeroSandbox coordinates (upper TE -> LE -> lower TE)."""
    import aerosandbox as asb
    import airfoil.airfoil_model as am
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    zc = np.asarray(am.camber_line(x, a1, a2), float)
    ht = 0.5 * np.asarray(am.thickness_at(x, tc), float)
    # close the trailing edge: the four-digit polynomial leaves it open by
    # a fraction of a percent, and AeroSandbox's camber-line extraction from
    # a blunt edge sends the vortex lattice singular on narrow panels
    ht = ht - x * ht[-1]
    up = np.stack([x, zc + ht], 1)[::-1]
    lo = np.stack([x, zc - ht], 1)[1:]
    # fitted to a Kulfan (CST) airfoil: smooth, which the vortex lattice's
    # camber-line extraction needs (the raw coordinates send it singular on
    # fine meshes), and NeuralFoil's native input
    return asb.Airfoil(coordinates=np.vstack([up, lo])).to_kulfan_airfoil()


def stations(p):
    """(y, chord, le x, le z, twist deg, t/c, a1, a2) at the root, the centre
    strip's edge, the break and the tip, as the strip model lofts them."""
    semi = 0.5 * p.span
    rhw = p.root_half_width
    semi_t = semi - rhw
    yb = p.break_t * semi_t
    tan_in = np.tan(np.radians(p.le_sweep_deg))
    tan_out = np.tan(np.radians(p.le_sweep_outer_deg))
    le_b, le_t = tan_in * yb, tan_in * yb + tan_out * (semi_t - yb)
    root = (p.root_chord, 0.0, 0.0, p.twist_root_deg, p.tc_root, p.a1_root, p.a2_root)
    return [(0.0,) + root, (rhw,) + root,
            (rhw + yb, p.break_chord, le_b, p.z_break, p.twist_break_deg, p.tc_break,
             p.a1_break, p.a2_break),
            (semi, p.tip_chord, le_t, p.z_tip, p.twist_tip_deg, p.tc_tip,
             p.a1_tip, p.a2_tip)]


def airplane(p):
    import aerosandbox as asb
    xsecs = []
    for y, c, le, z, tw, tc, a1, a2 in stations(p):
        # our incidence turns the section about its quarter chord with the
        # untwisted LE at (le, z); AeroSandbox's turns it about its LE
        r = np.radians(tw)
        xsecs.append(asb.WingXSec(
            xyz_le=[le + 0.25 * c * (1.0 - np.cos(r)), y, z + 0.25 * c * np.sin(r)],
            chord=c, twist=tw, airfoil=_airfoil(tc, a1, a2)))
    wing = asb.Wing(name="wing", symmetric=True, xsecs=xsecs)
    return asb.Airplane(wings=[wing], xyz_ref=[p.cgX, 0.0, p.cgZ],
                        s_ref=p.wing_area, c_ref=wing.mean_aerodynamic_chord(),
                        b_ref=p.span)


def _ours(p, strips, alpha, beta):
    """(lift, drag, side, roll, pitch, yaw) from the strip model, in wind
    axes for the forces and AeroSandbox's geometry axes for the moments."""
    a, b = np.radians(alpha), np.radians(beta)
    vel = V * np.array([np.cos(b) * np.cos(a), np.sin(b), np.cos(b) * np.sin(a)])
    F, M = wm.forces_moments(p, strips, vel, np.zeros(3), 0.0, 0.0, (0.0, 0.0))
    drag = -F @ vel / V
    lift = F @ np.array([np.sin(a), 0.0, -np.cos(a)])
    # aero body (x fwd, y right, z down) -> geometry (x aft, y right, z up):
    # a half turn about y, which takes moments the same way as vectors
    return lift, drag, F[1], -M[0], M[1], -M[2]


# AeroSandbox's vortex lattice goes singular on these planforms when the
# spanwise mesh is fine (a narrow centre strip next to cosine-clustered
# panels puts collocation points on trailing legs); a wake aligned with the
# wind and a moderate mesh converge.  Every VLM result is run on two meshes,
# and one that moves by more than VLM_TOL between them is reported as
# unconverged rather than trusted.
VLM_MESHES = (6, 10)
VLM_TOL = 0.03


def _theirs(ap, solver, alpha, beta, res=VLM_MESHES[0]):
    """As _ours, from AeroSandbox; NaN where its solver fails.  The wind-
    aligned wake converges in angle of attack but not in sideslip, where
    the default (body-aligned) wake is the one that behaves."""
    import aerosandbox as asb
    op = asb.OperatingPoint(velocity=V, alpha=alpha, beta=beta)
    try:
        if solver == "VLM":
            r = asb.VortexLatticeMethod(ap, op, spanwise_resolution=res, chordwise_resolution=8,
                                        align_trailing_vortices_with_wind=(beta == 0.0)).run()
        else:
            r = asb.LiftingLine(ap, op, spanwise_resolution=8).run()
    except np.linalg.LinAlgError:
        return (np.nan,) * 6
    f = lambda k: float(np.asarray(r[k]).ravel()[0])
    M = np.asarray(r["M_g"], float).ravel()
    return f("L"), f("D"), f("Y"), M[0], M[1], M[2]


def summarize(rows, p, mac):
    """Lift slope (/deg), zero-lift alpha (deg), static margin (fraction of
    MAC, from dCm/dCL), roll and yaw per degree of sideslip (N m), drag at
    CL_CRUISE (N)."""
    q = 0.5 * wm.RHO * V ** 2
    a = ALPHAS
    L = np.array([r[0] for r in rows["alpha"]])
    D = np.array([r[1] for r in rows["alpha"]])
    My = np.array([r[4] for r in rows["alpha"]])
    k = (a >= -2) & (a <= 6) & np.isfinite(L) & np.isfinite(My)
    if k.sum() < 3:
        return dict.fromkeys(("CL_a/deg", "alpha_0", "static_margin", "roll/deg beta",
                              "yaw/deg beta", "drag@CL0.3"), np.nan)
    slope, inter = np.polyfit(a[k], L[k], 1)
    dm = np.polyfit(L[k], My[k], 1)[0]
    cl = L / (q * p.wing_area)
    d_cruise = np.interp(CL_CRUISE, cl, D)
    b0, b1 = rows["beta"]
    return {"CL_a/deg": slope / (q * p.wing_area), "alpha_0": -inter / slope,
            # stable (neutral point aft of the CG) is a nose-down moment
            # growing with lift: dM/dL < 0, margin (x_np - x_cg)/MAC > 0
            "static_margin": -dm / mac,
            "roll/deg beta": (b1[3] - b0[3]) / BETA, "yaw/deg beta": (b1[5] - b0[5]) / BETA,
            "drag@CL0.3": d_cruise}


def check(path):
    import aerosandbox as asb  # noqa: F401  (fail early if missing)
    with open(path) as f:
        doc = json.load(f)
    p = wm.Params(doc)
    strips = wm.build_strips(p)
    ap = airplane(p)
    mac = ap.c_ref
    out = {}
    for name in ("strip", "VLM", "LL"):
        fn = ((lambda a, b: _ours(p, strips, a, b)) if name == "strip"
              else (lambda a, b, n=name: _theirs(ap, n, a, b)))
        rows = {"alpha": [fn(a, 0.0) for a in ALPHAS],
                "beta": [fn(4.0, 0.0), fn(4.0, BETA)]}
        out[name] = summarize(rows, p, mac)
        if name == "VLM":
            # the same lift slope, pitch slope and sideslip roll on a finer mesh
            f_rows = {"alpha": [_theirs(ap, "VLM", a, 0.0, VLM_MESHES[1]) for a in ALPHAS],
                      "beta": [_theirs(ap, "VLM", 4.0, 0.0, VLM_MESHES[1]),
                               _theirs(ap, "VLM", 4.0, BETA, VLM_MESHES[1])]}
            f_out = summarize(f_rows, p, mac)
            for k in list(out[name]):
                a_, b_ = out[name][k], f_out[k]
                ok = np.isfinite(a_) and np.isfinite(b_) and abs(b_ - a_) <= VLM_TOL * max(abs(a_), 1e-9)
                if not ok and k in ("alpha_0", "static_margin"):     # near zero: absolute
                    ok = np.isfinite(a_) and np.isfinite(b_) and abs(b_ - a_) < 0.01
                if not ok:
                    out[name][k] = np.nan
    return doc.get("label", path), out


def main():
    for path in sys.argv[1:]:
        label, out = check(path)
        print(f"\n{label}")
        keys = list(out["strip"])
        print("  (nan: the solver failed, or for VLM did not converge between meshes)")
        print(f"  {'':8}" + "".join(f"{k:>15}" for k in keys))
        for name, r in out.items():
            print(f"  {name:8}" + "".join(f"{r[k]:15.4g}" for k in keys))


if __name__ == "__main__":
    main()
