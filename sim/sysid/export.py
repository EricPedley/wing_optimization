"""A fit (sim.sysid.fit) as a wing config the SITL flies: the base config with the fitted
physical parameters written in and the coefficient corrections as its aeroCorrection block.

    uv run python -m sim.sysid.export FIT.npz OUT.json [--wing BASE.json] [--only cg,flap,...]

The SITL's servo maps both elevons about one centre (servo.centerUs, 1500 us) while the flown FC
centres the right servo at 1550 us; the fit reads deflections about each servo's FC centre, so
the right offset here carries the difference.  aeroCorrection and servo.offsetDeg{L,R} need the
SimITL with those (the sysid build); an unpatched SimITL ignores them.
"""
import argparse
import json

import numpy as np

from sim.sysid import fit as F

FC_CENTER_US = {"L": 1500.0, "R": 1550.0}
CORR = ["dCL0", "dCLa", "dCY_b", "dCm0", "dCm_a", "dCm_q", "dCl_b", "dCl_p", "dCl_r",
        "dCn_b", "dCn_p", "dCn_r", "dCn_da", "dCm_de", "dCl_da"]
CORR_LON = ["dCL0", "dCLa", "dCm0", "dCm_a", "dCm_q", "dCm_de"]


def params(path):
    """A fit's parameters by name; ones it predates are at their prior."""
    f = np.load(path)
    th, _ = F.Model.prior()
    names = [str(n) for n in f["names"]] if "names" in f else F.NAMES
    for i, n in enumerate(names):
        if n in F.NAMES:
            th[F.NAMES.index(n)] = f["x"][i]
    return {n: float(v) for n, v in F.Model.unpack(th).items()}


def to_wing(P, base=F.WING, groups=None):
    """groups: which parts to apply (None: all) -- cg flap flapdrag servo offsets thrust yaw cda inertia, and corr / corrlon / corrlat / a correction's name."""
    w = json.load(open(base))
    m = F.Model(base)
    use = (lambda g: True) if groups is None else (lambda g: g in groups)
    if use("cg"):
        w["cgX"] = w["cgX"] + P["d_cgx_mm"] * 1e-3
    a = w["aero"]
    if use("flap"):
        a["flapEffectiveness"] = a["flapEffectiveness"] * P["k_flap"]
    if use("flapdrag"):
        a["flapDragK"] = a["flapDragK"] * P["k_flapdrag"]
    if use("cda"):
        a["parasiteCdA"] = a["parasiteCdA"] * P["k_cda"]
    sv = w["servo"]
    if use("servo"):
        sv["tauSec"] = P["servo_tau"]
        sv["delaySec"] = P["servo_delay"]
    off = {"L": 0.0, "R": 0.0}
    if use("offsets"):
        off = {"L": P["elev_sym0"] + P["elev_diff0"], "R": P["elev_sym0"] - P["elev_diff0"]}
    # the SITL's command about centerUs, signed per side: the FC's centre isn't it on the right
    for side, sgn in (("L", sv["signL"]), ("R", sv["signR"])):
        off[side] -= sgn * (FC_CENTER_US[side] - sv["centerUs"]) * sv["degPerUs"]
    sv["offsetDegL"], sv["offsetDegR"] = off["L"], off["R"]
    if use("thrust"):
        w["thrustScale"] = w["thrustScale"] * P["k_thrust"]
    if use("yaw"):
        w["yawAuthorityScale"] = w.get("yawAuthorityScale", 1.0) * P["k_yawauth"]
    if use("inertia"):
        k = {"x": P.get("k_Ixx", 1.0), "y": P.get("k_Iyy", 1.0), "z": P.get("k_Izz", 1.0)}
        I = w["inertia"]
        for ax in "xyz":
            I[ax + ax] = I[ax + ax] * k[ax]
        for a, b in (("x", "y"), ("x", "z"), ("y", "z")):
            I[a + b] = I[a + b] * (k[a] * k[b]) ** 0.5
    # corrections: "corr" all, "corrlon" / "corrlat" the longitudinal / lateral ones, or by name
    on = [k for k in CORR if use("corr") or use(k) or (use("corrlon") and k in CORR_LON)
          or (use("corrlat") and k not in CORR_LON)]
    if on:
        c = {k: (P[k] if k in on else 0.0) for k in CORR}
        c.update(S=m.S, b=m.b, cbar=m.cbar)
        w["aeroCorrection"] = c
    return w


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit")
    ap.add_argument("out")
    ap.add_argument("--wing", default=F.WING)
    ap.add_argument("--only", help="comma list of groups")
    a = ap.parse_args()
    P = params(a.fit)
    w = to_wing(P, a.wing, None if not a.only else a.only.split(","))
    json.dump(w, open(a.out, "w"), indent=1)
    print(a.out, {k: w["servo"].get(k) for k in ("offsetDegL", "offsetDegR", "tauSec", "delaySec")})
