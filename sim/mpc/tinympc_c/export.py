"""Write a TinyMPC controller (sim/mpc/controller.py) as C data for tiny.c,
with test vectors: the scaled error states a closed-loop run fed the Python
solver, and what it answered.

    PYTHONPATH=. uv run --with tinympc python -m sim.mpc.tinympc_c.export OUTDIR [--scen mixed120]
"""

import argparse
import os

import numpy as np
from scipy.linalg import solve_discrete_are


def cache(ctrl):
    """(A, B, Kinf, Quu_inv, AmBKt) of the scaled problem, as TinyMPC uses them."""
    As, Bs, Qs, Rs = ctrl.scaled
    rho = ctrl.rho
    n, m = Bs.shape
    Qr, Rr = Qs + rho * np.eye(n), Rs + rho * np.eye(m)
    Pinf = solve_discrete_are(As, Bs, Qr, Rr)
    Quu_inv = np.linalg.inv(Rr + Bs.T @ Pinf @ Bs)
    Kinf = Quu_inv @ Bs.T @ Pinf @ As
    return As, Bs, Kinf, Quu_inv, (As - Bs @ Kinf).T


def c_array(name, a, ctype="const float"):
    a = np.atleast_1d(np.asarray(a, float))
    dims = "".join(f"[{d}]" for d in a.shape)
    def body(x):
        if x.ndim == 1:
            return "{" + ", ".join(f"{v:.9e}f" for v in x) + "}"
        return "{\n  " + ",\n  ".join(body(r) for r in x) + "}"
    return f"{ctype} {name}{dims} = {body(a)};\n"


def write(ctrl, outdir, E=None, Uexp=None, iters=None):
    os.makedirs(outdir, exist_ok=True)
    A, B, K, Quu, AmBKt = cache(ctrl)
    n, m = B.shape
    lo, hi = ctrl.x_bounds()
    h = ["#pragma once\n", f"#define TINY_NX {n}\n#define TINY_NU {m}\n#define TINY_NH {ctrl.N}\n",
         "/* The solver's matrices are copied to RAM by tiny_data_load() (tiny_init\n"
         " * calls it): read from flash, every load pays the wait states (on the\n"
         " * STM32G4 at 168 MHz that made a solve ~5x slower), and a never-written\n"
         " * initialized array gets promoted to flash by LTO. */\n"]
    mats = [("tiny_A", A), ("tiny_B", B), ("tiny_Kinf", K), ("tiny_Quu_inv", Quu), ("tiny_AmBKt", AmBKt),
            ("tiny_xmin", lo / ctrl.sx), ("tiny_xmax", hi / ctrl.sx),
            ("tiny_umin", ctrl.u_lo / ctrl.su), ("tiny_umax", ctrl.u_hi / ctrl.su)]
    for nm, a in mats:
        h.append(f"extern float {nm}" + "".join(f"[{d}]" for d in np.shape(a)) + ";\n")
    h.append("extern const float tiny_rho, tiny_abs_pri_tol, tiny_abs_dua_tol;\nextern const int tiny_max_iter, tiny_shift;\n"
             "void tiny_data_load(void);\n")
    with open(os.path.join(outdir, "tiny_data.h"), "w") as f:
        f.writelines(h)
    c = ['#include <string.h>\n#include "tiny_data.h"\n\n']
    for nm, a in mats:
        c.append(c_array(nm + "_flash", a, "static const float"))
        c.append(f"float {nm}" + "".join(f"[{d}]" for d in np.shape(a)) + ";\n")
    c.append("\nvoid tiny_data_load(void)\n{\n")
    for nm, _ in mats:
        c.append(f"    memcpy({nm}, {nm}_flash, sizeof({nm}));\n")
    c.append("}\n\n")
    c.append(f"const float tiny_rho = {ctrl.rho:.9e}f;\nconst float tiny_abs_pri_tol = {ctrl.tol:.9e}f;\n"
             f"const float tiny_abs_dua_tol = {ctrl.tol:.9e}f;\nconst int tiny_max_iter = {ctrl.max_iter};\n"
             f"const int tiny_shift = {int(getattr(ctrl, 'shift', False))};\n")
    with open(os.path.join(outdir, "tiny_data.c"), "w") as f:
        f.writelines(c)
    if E is not None:
        k = len(E)
        v = ["#pragma once\n#include \"tiny_data.h\"\n", f"#define TINY_NVEC {k}\n",
             c_array("tiny_vec_x0", np.asarray(E) / ctrl.sx, "static const float"),
             c_array("tiny_vec_u", np.asarray(Uexp) / ctrl.su, "static const float"),
             "static const short tiny_vec_iters[%d] = {%s};\n" % (k, ", ".join(str(int(i)) for i in iters))]
        with open(os.path.join(outdir, "tiny_vectors.h"), "w") as f:
            f.writelines(v)


class Recorder:
    """Wraps a controller to keep the error states its solver was asked about
    and its answers (the controller's own __call__ still runs, servo
    estimate and all)."""

    def __init__(self, ctrl):
        self.c = ctrl
        self.E, self.U = [], []
        solve = ctrl.solve

        def rec(e):
            du = solve(e)
            self.E.append(np.array(e))
            self.U.append(np.array(du))
            return du
        ctrl.solve = rec
        for a in ("us", "u_lo", "u_hi", "xs"):
            setattr(self, a, getattr(ctrl, a))

    @property
    def iters(self):
        return self.c.iters

    def __call__(self, t, x):
        return self.c(t, x)


def main():
    from sim.mpc import linearize as L, scenarios as S
    from sim.mpc.controller import TinyADMM
    from sim.mpc.plant import Plant
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--scen", default="mixed120")
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--budget-us", type=float, default=1000.0, help="iteration cap from the modelled cost; 0: --max-iter")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--drop", default="pwmf", help="comma list of servo,rpm,pwmf")
    ap.add_argument("--no-shift", action="store_true")
    a = ap.parse_args()
    P = Plant(S.WING)
    P.vfull = 4.05
    xs, us, _, _ = L.hover_trim(P)
    drop = tuple(d for d in a.drop.split(",") if d)
    mk = lambda: TinyADMM(P, xs, us, mode="att", N=a.N, rho=a.rho, max_iter=a.max_iter, w_max=8.0,
                          weights=dict(q_om=(16, 16, 16)), drop=drop, servo_est=(P.servo_tau, P.servo_rate),
                          budget_us=a.budget_us or None, shift=not a.no_shift)
    rec = Recorder(mk())
    S.run(P, xs, us, rec, S.SCENARIOS[a.scen], hold=1.0)
    write(mk(), a.outdir, rec.E, rec.U, rec.iters)
    print(f"wrote {a.outdir}: n={rec.c.n} m=4 N={a.N} cap={rec.c.max_iter} shift={not a.no_shift}, "
          f"{len(rec.E)} vectors, iters mean {np.mean(rec.iters):.1f} max {np.max(rec.iters)}")


if __name__ == "__main__":
    main()
