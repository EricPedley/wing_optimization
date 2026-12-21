"""Collect the CFD runs (sim/cfd/case.py, run on the host by queue.py) and compare them with
sim/wing_jax.py at the same flow.

    JAX_PLATFORMS=cpu uv run python -m sim.cfd.collect RUN_ROOT [--wing sim/wings/pod_abs_trim.json]
        [--out sim/cfd/results_pod_abs_trim.json]

A run's force and moment are the mean of its last AVG iterations (their spread is the
convergence figure), per patch and total, body frame about the CG (x nose, y right, z belly).
Coefficients use wing_jax's reference: S the strips' area, b the span, c = S / b.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

AVG = 200
PATCHES = ("body", "elevonL", "elevonR")


def read_dat(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    a = np.array([[float(v) for v in re.sub(r"[()]", " ", " ".join(r)).split()] for r in rows])
    return a[:, 0], a[:, 1:4]                    # iteration, total (pressure + viscous)


def run_result(d):
    flow = open(os.path.join(d, "FLOW")).read().split()
    flow = {flow[i]: flow[i + 1] for i in range(0, len(flow), 2)}
    out = {"V": float(flow["V"]), "alpha": float(flow["alpha"]), "beta": float(flow["beta"]),
           "turb": flow.get("turb", "kOmegaSST"), "mesh": open(os.path.join(d, "MESH")).read().strip(),
           "rate": flow.get("rate", ""), "omega_rate": float(flow.get("omega", 0.0))}
    F = np.zeros(3); M = np.zeros(3); sF = np.zeros(3); sM = np.zeros(3); n = 0
    for p in PATCHES:
        fs = sorted(glob.glob(os.path.join(d, f"postProcessing/forces_{p}/*/force.dat")))
        ms = sorted(glob.glob(os.path.join(d, f"postProcessing/forces_{p}/*/moment.dat")))
        if not fs:
            return None
        it, f = read_dat(fs[-1])
        _, m = read_dat(ms[-1])
        k = slice(-AVG, None)
        out[p] = dict(F=f[k].mean(0).tolist(), M=m[k].mean(0).tolist())
        F += f[k].mean(0); M += m[k].mean(0)
        sF += f[k].std(0) ** 2; sM += m[k].std(0) ** 2
        n = int(it[-1])
    out.update(F=F.tolist(), M=M.tolist(), F_sd=np.sqrt(sF).tolist(), M_sd=np.sqrt(sM).tolist(), iters=n)
    return out


def reference(wing):
    from sim import wing_config, wing_jax
    p = wing_config.load(wing)
    w = wing_jax.wing_from_params(p)
    s = wing_jax.strips(w, p.num_strips)
    S = float(np.sum(np.asarray(s["chord"]) * np.asarray(s["dy"])))
    b = float(w["span"])
    return w, s, dict(S=S, b=b, c=S / b)


def body_rate(V, alpha, beta, rate, omega):
    """The body rate of an SRF run (case.srf_case): q about body y, p about the flight path."""
    a, b = np.radians(alpha), np.radians(beta)
    if rate == "q":
        return np.array([0.0, omega, 0.0])
    if rate == "p":
        return omega * np.array([np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)])
    return np.zeros(3)


def model(w, s, V, alpha, beta, dL, dR, om=np.zeros(3)):
    import jax.numpy as jnp
    from sim import wing_jax
    a, bb = np.radians(alpha), np.radians(beta)
    v = V * np.array([np.cos(a) * np.cos(bb), np.sin(bb), np.sin(a) * np.cos(bb)])
    F, M = wing_jax.forces_moments(w, s, jnp.asarray(v), jnp.asarray(om), jnp.array([dL, dR]), jnp.zeros(2))
    return np.asarray(F), np.asarray(M)


def coeffs(F, M, V, alpha, beta, ref, rho=1.225):
    """Wind-axis lift and drag, body-axis moment coefficients (Cl roll, Cm pitch, Cn yaw)."""
    q = 0.5 * rho * V ** 2
    a, b = np.radians(alpha), np.radians(beta)
    xw = np.array([np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)])    # the airflow's
    zl = np.array([-np.sin(a), 0.0, np.cos(a)])                                 # lift: -z_wind
    D = -float(np.dot(F, xw))
    L = -float(np.dot(F, zl))
    Y = float(F[1])
    S, bs, c = ref["S"], ref["b"], ref["c"]
    return dict(CL=L / (q * S), CD=D / (q * S), CY=Y / (q * S), Cl=M[0] / (q * S * bs),
                Cm=M[1] / (q * S * c), Cn=M[2] / (q * S * bs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--wing", default="sim/wings/pod_abs_trim.json")
    ap.add_argument("--out", default="sim/cfd/results_pod_abs_trim.json")
    a = ap.parse_args()
    w, s, ref = reference(a.wing)
    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, "*"))):
        if not os.path.exists(os.path.join(d, "FLOW")) or not os.path.exists(os.path.join(d, "DONE")):
            continue
        r = run_result(d)
        if r is None:
            continue
        m = re.search(r"dL([+-][\d.]+)_dR([+-][\d.]+)", r["mesh"])
        dL, dR = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
        lev = re.search(r"mesh_(\w+?)_dL", r["mesh"])
        r.update(name=os.path.basename(d), dL=dL, dR=dR, level=lev.group(1) if lev else "?")
        r["cfd"] = coeffs(np.array(r["F"]), np.array(r["M"]), r["V"], r["alpha"], r["beta"], ref)
        r["body_rate"] = body_rate(r["V"], r["alpha"], r["beta"], r["rate"], r["omega_rate"]).tolist()
        Fm, Mm = model(w, s, r["V"], r["alpha"], r["beta"], dL, dR, np.array(r["body_rate"]))
        r["wing_jax"] = dict(F=Fm.tolist(), M=Mm.tolist(),
                             **coeffs(Fm, Mm, r["V"], r["alpha"], r["beta"], ref))
        rows.append(r)
    json.dump(dict(ref=ref, wing=a.wing, runs=rows), open(a.out, "w"), indent=1)
    print(f"reference S {ref['S']:.5f} m2  b {ref['b']:.4f} m  c {ref['c']:.4f} m; {len(rows)} runs -> {a.out}")
    print(f"{'run':32s} {'mesh':7s} {'a':>5s} {'b':>4s} {'dL':>5s} {'dR':>5s} | {'CL':>6s} {'CD':>6s} {'Cm':>7s} {'Cl':>7s} {'Cn':>7s} | wing_jax {'CL':>6s} {'CD':>6s} {'Cm':>7s} {'Cl':>7s} {'Cn':>7s} | Mx My Mz sd (mN m)")
    for r in sorted(rows, key=lambda r: (r["level"], r["rate"], r["dL"], r["dR"], r["beta"], r["alpha"])):
        c, j = r["cfd"], r["wing_jax"]
        print(f"{r['name']:32s} {r['level']:7s} {r['alpha']:5.1f} {r['beta']:4.1f} {r['dL']:5.1f} {r['dR']:5.1f} | "
              f"{c['CL']:6.3f} {c['CD']:6.3f} {c['Cm']:7.4f} {c['Cl']:7.4f} {c['Cn']:7.4f} |          "
              f"{j['CL']:6.3f} {j['CD']:6.3f} {j['Cm']:7.4f} {j['Cl']:7.4f} {j['Cn']:7.4f} | "
              + " ".join(f"{1e3 * v:.2f}" for v in r["M_sd"]))


if __name__ == "__main__":
    main()
