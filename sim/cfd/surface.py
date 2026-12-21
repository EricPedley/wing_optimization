"""Where the flow separates on the airframe: a diagnostic run's walls (sim/cfd/case.py with KEEP,
foamToVTK of the body and elevon patches) -- reversed flow (the near-wall flow running to the nose,
against the freestream's -x) on the upper (dorsal, -z) and lower surfaces, and a plan-view picture of it.

    uv run --with pyvista --with matplotlib python -m sim.cfd.surface RUN_DIR [OUT.png]
"""
import glob
import os
import sys

import numpy as np


def load(run):
    import pyvista as pv
    parts = []
    for f in sorted(glob.glob(os.path.join(run, "VTK", "**", "*.vtp"), recursive=True)):
        name = os.path.basename(os.path.dirname(f)) if "boundary" in f else os.path.basename(f)
        m = pv.read(f)
        m = m.cell_data_to_point_data() if "wallShearStress" not in m.point_data else m
        parts.append((f, m))
    return parts


def stats(parts):
    rows = []
    for f, m in parts:
        m = m.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False)
        c = m.cell_centers().points
        tau = m.cell_data["wallShearStress"] if "wallShearStress" in m.cell_data else None
        if tau is None:
            continue
        area = m.compute_cell_sizes()["Area"]
        n = m.cell_data["Normals"]
        up = n[:, 2] < -0.3                         # facing dorsal (z is down)
        lo = n[:, 2] > 0.3
        # OpenFOAM's wallShearStress is the wall's force on the fluid (-(R_eff . n)): it points
        # against the near-wall flow.  The freestream runs -x, so attached flow has tau_x > 0 and
        # reversed flow tau_x < 0
        rev = tau[:, 0] < 0
        for nm, k in (("upper", up), ("lower", lo)):
            A = area[k].sum()
            rows.append((os.path.relpath(f), nm, A, area[k & rev].sum() / max(A, 1e-12)))
    return rows


def picture(parts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, side in zip(axs, ("upper", "lower")):
        for f, m in parts:
            if "wallShearStress" not in m.cell_data:
                continue
            tri = m.triangulate().compute_normals(cell_normals=True, point_normals=False,
                                                  auto_orient_normals=False)
            nn = tri.cell_data["Normals"]
            k = nn[:, 2] < -0.3 if side == "upper" else nn[:, 2] > 0.3
            tau = tri.cell_data["wallShearStress"][:, 0]
            faces = tri.faces.reshape(-1, 4)[:, 1:]
            pts = tri.points
            polys = pts[faces[k]][:, :, [1, 0]] * 1e3            # plan view: y right, x nose up
            pc = PolyCollection(polys, array=np.clip(tau[k], -0.3, 0.3), cmap="RdBu", edgecolors="none")
            pc.set_clim(-0.3, 0.3)
            ax.add_collection(pc)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_title(f"{side} surface: streamwise skin friction (Pa); red = reversed flow")
        ax.set_xlabel("y (mm, right)")
        ax.set_ylabel("x (mm, nose)")
    fig.colorbar(pc, ax=axs, shrink=0.7)
    fig.savefig(out, dpi=90)


if __name__ == "__main__":
    run = sys.argv[1]
    parts = load(run)
    print("patches:", [os.path.relpath(f, run) for f, _ in parts])
    for f, side, A, frac in stats(parts):
        print(f"{f:60s} {side}: area {A * 1e4:6.1f} cm2, reversed {100 * frac:5.1f} %")
    if len(sys.argv) > 2:
        picture(parts, sys.argv[2])
