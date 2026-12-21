"""The CFD campaign for a wing: its meshes and runs, written as cases plus a QUEUE in priority
order (sim/cfd/queue.py runs it on the host).

    uv run --with build123d --with shapely --with trimesh --with manifold3d \
        python -m sim.cfd.plan sim/wings/pod_abs_trim.json RUN_ROOT [--iters 1000] [--nproc 12]

Then copy RUN_ROOT (plus sim/cfd/foam.sh, queue.py) to the host and `nohup python3 queue.py QUEUE &`.
Already-queued lines are kept, so re-running adds new cases at the end.
"""
import argparse
import os
import shutil

from sim.cfd import case, geometry

V = 11.0
# (elevons L, R deg; mesh level; [(alpha, beta), ...]) in priority order
CAMPAIGN = [
    ((0, 0), "coarse", [(4, 0), (0, 0), (8, 0), (-4, 0), (12, 0)]),      # pitch stability, Cm0
    ((10, 10), "coarse", [(2, 0), (6, 0)]),                              # symmetric elevon
    ((10, -10), "coarse", [(2, 0), (6, 0)]),                             # differential at 0 droop
    ((20, 0), "coarse", [(2, 0), (6, 0)]),                               # differential at +10 droop
    ((0, 0), "medium", [(0, 0), (8, 0)]),                                # mesh sensitivity
    ((-10, -10), "coarse", [(2, 0), (6, 0)]),
    ((0, 0), "coarse", [(4, 5), (4, -5), (2, 0), (6, 0), (10, 0), (14, 0)]),
]
# rate derivatives (SRFSimpleFoam): (elevons, mesh level, [(alpha, rate, omega rad/s), ...])
RATES = [
    ((0, 0), "coarse", [(4, "q", 5.0), (4, "p", 8.0), (4, "q", -5.0)]),
]


def mesh_name(level, dL, dR):
    return f"mesh_{level}_dL{dL:+g}_dR{dR:+g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wing")
    ap.add_argument("root")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--cad", help="wing_cad output (default ROOT/geometry/cad)")
    a = ap.parse_args()
    geo = os.path.join(a.root, "geometry")
    defls = sorted({d for d, _, _ in CAMPAIGN})
    geometry.export(a.wing, geo, a.cad or os.path.join(geo, "cad"), defls)
    qf = os.path.join(a.root, "QUEUE")
    queued = [l.strip() for l in open(qf)] if os.path.exists(qf) else []
    lines = list(queued)
    for (dL, dR), level, flows in CAMPAIGN:
        m = mesh_name(level, dL, dR)
        if not os.path.exists(os.path.join(a.root, m)):
            case.mesh_case(os.path.join(a.root, m), os.path.join(geo, f"dL{dL:+g}_dR{dR:+g}"), level, a.nproc)
        if f"mesh {m}" not in lines:
            lines.append(f"mesh {m}")
        for al, be in flows:
            r = f"run_{level}_dL{dL:+g}_dR{dR:+g}_a{al:+g}_b{be:+g}"
            if not os.path.exists(os.path.join(a.root, r)):
                case.run_case(os.path.join(a.root, r), os.path.join(a.root, m), V, al, be, a.iters, a.nproc)
            if f"run {r}" not in lines:
                lines.append(f"run {r}")
    for (dL, dR), level, flows in RATES:
        m = mesh_name(level, dL, dR)
        for al, rate, om in flows:
            r = f"srf_{level}_dL{dL:+g}_dR{dR:+g}_a{al:+g}_{rate}{om:+g}"
            if not os.path.exists(os.path.join(a.root, r)):
                case.srf_case(os.path.join(a.root, r), os.path.join(a.root, m), V, al, rate, om, a.iters, a.nproc)
            if f"run {r}" not in lines:
                lines.append(f"run {r}")
    open(qf, "w").write("\n".join(lines) + "\n")
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("foam.sh", "queue.py"):
        shutil.copy(os.path.join(here, f), os.path.join(a.root, f))
    print(f"{len(lines)} jobs in {qf}")


if __name__ == "__main__":
    main()
