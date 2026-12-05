"""Cross-check the strip model against AVL (Drela's vortex lattice) on a sim
wing config.

    uv run python -m sim.avl_check sim/as_built.json sim/wings/notch_wing.json ...

The strip model (sim/wing_jax.py and its C++ twin) is sweep
theory on independent strips under a planar Prandtl lifting line: it cannot
see what the wake vortices of a cranked, notched or podded planform do to
each other.  AVL lays horseshoe vortices over every panel's camber surface
and solves them together, so it does see that.  It is inviscid and small-
angle (no stall, no profile drag), so this compares what it is good at, the
stability and control derivatives at a cruise attitude:

  CLa      lift slope, /rad
  Xnp      neutral point, m aft of the root LE (static margin vs the CG)
  Clb Cnb  roll and yaw from sideslip, /rad, in stability axes as AVL
           reports them (stable roll negative, weathercock positive)
  Cm_e     pitch per degree of symmetric elevon
  Cmq      pitch damping, per q c / 2V (stable negative)
  Clp Cnr  roll and yaw damping, per p b / 2V and r b / 2V (stable negative)
  Cl_a     roll per degree of differential elevon

Each section goes to AVL with our airfoil (airfoil_model.thickness_at and
camber_line) and our incidence; AVL's incidence rotates the flow-tangency
condition rather than the geometry, so the section stays at its untwisted
leading edge, which is our convention too.  The centre strip is a lifting
surface in AVL (thin, so a pod or nose is a flat plate) -- the strip model's
overlap rule says it lifts less, and the difference shows how much that rule
matters.

AVL is the MIT binary (web.mit.edu/drela/Public/web/avl), found as $AVL or
~/tools/avl_dl/avl.
"""

import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

from sim import wing_config as wm, wing_jax

AVL = os.environ.get("AVL", os.path.expanduser("~/tools/avl_dl/avl"))
V = 12.0
ALPHA = 4.0
N_CHORD = 10
SPAN_PER_M = 200        # spanwise vortices per metre of span, per side


def _airfoil_lines(tc, a1, a2, n=41):
    import airfoil.airfoil_model as am
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    zc = np.asarray(am.camber_line(x, a1, a2), float)
    ht = 0.5 * np.asarray(am.thickness_at(x, tc), float)
    ht = ht - x * ht[-1]                     # closed trailing edge
    pts = np.vstack([np.stack([x, zc + ht], 1)[::-1], np.stack([x, zc - ht], 1)[1:]])
    return ["AIRFOIL"] + [f"{px:.6f} {pz:.6f}" for px, pz in pts]


def sections(p):
    """(y, chord, le x, le z, incidence deg, t/c, a1, a2, on elevon) at
    every station AVL needs: root, centre strip edge, break, tip, and both
    elevon ends, interpolated as the strip model lofts them."""
    semi = 0.5 * p.span
    rhw = p.root_half_width
    semi_t = semi - rhw
    yb = p.break_t * semi_t
    tan_in = np.tan(np.radians(p.le_sweep_deg))
    tan_out = np.tan(np.radians(p.le_sweep_outer_deg))
    ys = sorted({0.0, rhw, rhw + yb, semi,
                 float(np.clip(p.elevon_in, 0.0, semi)), float(np.clip(p.elevon_out, 0.0, semi))})
    out = []
    for y in ys:
        t = float(np.clip((y - rhw) / max(semi_t, 1e-9), 0.0, 1.0))
        pw = lambda r, b, tip, u=t, ub=p.break_t: wm._pw(u, ub, r, b, tip)
        yt = max(y - rhw, 0.0)
        le = tan_in * min(yt, yb) + tan_out * max(yt - yb, 0.0)
        tcb, tbb = t ** p.camber_blend_exponent, p.break_t ** p.camber_blend_exponent
        ttw, tbt = t ** p.twist_exponent, p.break_t ** p.twist_exponent
        out.append(dict(
            y=y, chord=pw(p.root_chord, p.break_chord, p.tip_chord), le=le,
            z=pw(0.0, p.z_break, p.z_tip),
            inc=wm._pw(ttw, tbt, p.twist_root_deg, p.twist_break_deg, p.twist_tip_deg),
            tc=pw(p.tc_root, p.tc_break, p.tc_tip),
            a1=wm._pw(tcb, tbb, p.a1_root, p.a1_break, p.a1_tip),
            a2=wm._pw(tcb, tbb, p.a2_root, p.a2_break, p.a2_tip),
            flap=p.elevon_in - 1e-9 <= y <= p.elevon_out + 1e-9))
    # the hinge, straight from x_hinge of the chord at the elevon's inboard
    # end to x_hinge_outer at its outboard end: each section's own fraction
    ends = [next(s for s in out if abs(s["y"] - e) < 1e-12)
            for e in (np.clip(p.elevon_in, 0.0, semi), np.clip(p.elevon_out, 0.0, semi))]
    h0 = ends[0]["le"] + p.x_hinge * ends[0]["chord"]
    h1 = ends[1]["le"] + p.x_hinge_outer * ends[1]["chord"]
    for s in out:
        u = (s["y"] - ends[0]["y"]) / max(ends[1]["y"] - ends[0]["y"], 1e-9)
        s["xh"] = (h0 + u * (h1 - h0) - s["le"]) / s["chord"]
    return out


def avl_file(p, mac):
    secs = sections(p)
    lines = ["wing", "0.0", "0 0 0.0",
             f"{p.wing_area:.6f} {mac:.6f} {p.span:.6f}",
             f"{p.cgX:.6f} 0.0 {p.cgZ:.6f}", "0.0", "",
             "SURFACE", "wing", f"{N_CHORD} 1.0", "YDUPLICATE", "0.0", ""]
    for i, s in enumerate(secs):
        nxt = secs[i + 1]["y"] if i + 1 < len(secs) else s["y"]
        nspan = max(2, int(round((nxt - s["y"]) * SPAN_PER_M)))
        lines += ["SECTION",
                  f"{s['le']:.6f} {s['y']:.6f} {s['z']:.6f} {s['chord']:.6f} {s['inc']:.4f} {nspan} 1.0"]
        lines += _airfoil_lines(s["tc"], s["a1"], s["a2"])
        if s["flap"]:
            # hinge at the section's own chord fraction, axis along the hinge
            # line (AVL takes 0 0 0 as the line through the sections' hinges);
            # elevon positive trailing edge down, as in the strip model
            lines += ["CONTROL", f"elevator 1.0 {s['xh']:.4f} 0 0 0 1.0",
                      "CONTROL", f"aileron 1.0 {s['xh']:.4f} 0 0 0 -1.0"]
        lines.append("")
    return "\n".join(lines) + "\n"


def run_avl(p, mac):
    with tempfile.TemporaryDirectory() as d:
        geo, st = os.path.join(d, "wing.avl"), os.path.join(d, "wing.st")
        with open(geo, "w") as f:
            f.write(avl_file(p, mac))
        cmds = "\n".join(["LOAD wing.avl", "OPER", f"A A {ALPHA}", "X", "ST wing.st", "",
                          "QUIT"]) + "\n"
        r = subprocess.run([AVL], input=cmds, cwd=d, capture_output=True, text=True, timeout=120)
        if not os.path.exists(st):
            raise RuntimeError("AVL wrote no stability file:\n" + r.stdout[-2000:])
        txt = open(st).read()
    vals = {}
    for k, v in re.findall(r"([A-Za-z][A-Za-z0-9']*)\s*=\s*([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)", txt):
        vals.setdefault(k, float(v))
    return vals


def strip_derivs(p, mac):
    """The same derivatives from the strip model, by finite differences."""
    from sim import wing_jax as wj
    w = wj.wing_from_params(p)
    strips = wj.strips(w, p.num_strips)
    q, S, b = 0.5 * wm.RHO * V ** 2, p.wing_area, p.span

    def fm(alpha, beta=0.0, de=0.0, da=0.0, om=(0.0, 0.0, 0.0)):
        vel = wj.wind(V, alpha, beta)
        # elevons {left, right}: elevator both down, aileron right down
        F, M = wj.forces_moments(w, strips, vel, np.asarray(om, float), np.array([de - da, de + da]))
        return np.asarray(F), np.asarray(M)

    def lift(F, alpha):
        a = np.radians(alpha)
        return F @ np.array([np.sin(a), 0.0, -np.cos(a)])
    h = 0.5
    Fp, Mp = fm(ALPHA + h)
    Fm, Mm = fm(ALPHA - h)
    cla = (lift(Fp, ALPHA + h) - lift(Fm, ALPHA - h)) / np.radians(2 * h) / (q * S)
    cma = (Mp[1] - Mm[1]) / np.radians(2 * h) / (q * S * mac)
    _, Mb = fm(ALPHA, 2.0)
    _, Mb0 = fm(ALPHA, -2.0)
    clb = (Mb[0] - Mb0[0]) / np.radians(4.0) / (q * S * b)
    cnb = (Mb[2] - Mb0[2]) / np.radians(4.0) / (q * S * b)
    # AVL's derivatives are in stability axes (body axes turned by alpha
    # about y): roll and yaw mix by alpha, and at this much roll from
    # sideslip that is most of the yaw derivative
    ca, sa = np.cos(np.radians(ALPHA)), np.sin(np.radians(ALPHA))
    clb, cnb = clb * ca + cnb * sa, cnb * ca - clb * sa
    _, Me = fm(ALPHA, de=2.0)
    _, Me0 = fm(ALPHA, de=-2.0)
    _, Ma = fm(ALPHA, da=2.0)
    _, Ma0 = fm(ALPHA, da=-2.0)
    # rate damping: body rates of +-0.5 rad/s (q c / 2V ~ 0.003, small); AVL's
    # are in stability axes, the same rotation by alpha as for Clb / Cnb
    wr = 0.5
    dM = lambda i: (fm(ALPHA, om=wr * np.eye(3)[i])[1] - fm(ALPHA, om=-wr * np.eye(3)[i])[1]) / (2 * wr)
    Mp_, Mq_, Mr_ = dM(0), dM(1), dM(2)
    cmq = Mq_[1] * 2 * V / (q * S * mac * mac)
    clp_b, clr_b = Mp_[0] * 2 * V / (q * S * b * b), Mr_[0] * 2 * V / (q * S * b * b)
    cnp_b, cnr_b = Mp_[2] * 2 * V / (q * S * b * b), Mr_[2] * 2 * V / (q * S * b * b)
    # body -> stability axes for the p/r block: R = [[ca, sa], [-sa, ca]] on (x, z)
    Rm = np.array([[ca, sa], [-sa, ca]])
    D = Rm @ np.array([[clp_b, clr_b], [cnp_b, cnr_b]]) @ Rm.T
    return {"CLa": cla, "Xnp": p.cgX - cma / cla * mac, "Clb": clb, "Cnb": cnb,
            "Cm_e": (Me[1] - Me0[1]) / 4.0 / (q * S * mac),
            "Cl_a": (Ma[0] - Ma0[0]) / 4.0 / (q * S * b),
            "Cmq": cmq, "Clp": D[0, 0], "Cnr": D[1, 1]}


def check(path):
    with open(path) as f:
        doc = json.load(f)
    p = wm.Params(doc)
    # MAC of the drawn planform, by the same integral the optimizer uses
    ys = np.linspace(0.0, 0.5 * p.span, 400)
    secs = sections(p)
    c = np.interp(ys, [s["y"] for s in secs], [s["chord"] for s in secs])
    mac = float(np.trapezoid(c * c, ys) / np.trapezoid(c, ys))
    a = run_avl(p, mac)
    # AVL's control derivatives are per unit of control variable = per deg
    # (gain 1); its Cm and Cl signs are the standard ones, as ours
    avl = {"CLa": a["CLa"], "Xnp": a["Xnp"], "Clb": a["Clb"], "Cnb": a["Cnb"],
           "Cm_e": a.get("Cmd01", np.nan), "Cl_a": a.get("Cld02", np.nan),
           "Cmq": a.get("Cmq", np.nan), "Clp": a.get("Clp", np.nan), "Cnr": a.get("Cnr", np.nan)}
    return doc.get("label", path), p.cgX, mac, strip_derivs(p, mac), avl


def main():
    for path in sys.argv[1:]:
        label, cg, mac, ours, avl = check(path)
        print(f"\n{label}")
        print(f"  {'':6}" + "".join(f"{k:>11}" for k in ours) + f"{'margin':>11}")
        for name, r in (("model", ours), ("AVL", avl)):
            sm = (r["Xnp"] - cg) / mac
            print(f"  {name:6}" + "".join(f"{r[k]:11.4g}" for k in ours) + f"{sm * 100:10.1f}%")


if __name__ == "__main__":
    main()
