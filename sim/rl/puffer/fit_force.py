"""The force model the INS fuses to estimate the wind (ts_ins.h ts_ins_aero):
specific force along body x and z as a linear combination of features of the
body air velocity, per-side thrust (cT rpm^2) and the elevons (ts_ins_feat,
mirrored here), fitted to the plant's true specific force over closed-loop
flights in Dryden wind (the states the policy actually visits).  The
FlatINDI phi model's residual in flight is 2-5 m/s^2 biased in z -- INDI's
feedback absorbs it, a wind estimator cannot.

Writes record "fmodel" (2 x NF coefficients, then cT) into tailsitter.dat (both
PufferLib copies), replacing an older one.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.fit_force [--episodes 2] [--workers 4]
"""

import argparse
import os
import struct
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.rl.puffer import bench as B
from sim.rl.puffer import wind_stress as WS

NF = 16
DATS = [os.path.expanduser("~/code/PufferLib-tailsitter/ocean/tailsitter/tailsitter.dat"),
        os.path.expanduser("~/code/PufferLib5/ocean/tailsitter/tailsitter.dat")]
POLICY = os.path.expanduser("~/code/PufferLib5/ts_logs/ft_dryden.bin")


def feat(vb, T_rl, d_lr):
    """ts_ins_feat: vb (n, 3) body air velocity, T_rl (n, 2) thrust right / left (N), d_lr (n, 2) elevons left /
    right (deg) -> (n, NF)."""
    u, v, w = vb[:, 0], vb[:, 1], vb[:, 2]
    V = np.sqrt(u * u + v * v + w * w)
    T = T_rl.sum(1)
    ds = d_lr.sum(1)
    dTd = T_rl[:, 0] * d_lr[:, 1] + T_rl[:, 1] * d_lr[:, 0]
    one = np.ones_like(u)
    return np.stack([one, T, T * u, V * u, V * w, u * np.abs(u), w * np.abs(w), u * w, v * v,
                     dTd, V * u * ds, V * w * ds, ds, T * w, V * V * ds, np.sqrt(np.abs(T)) * u], 1)


def _episode(args):
    seed, w20, h = args
    WS.POL["trackwf_fit"] = dict(WS.POL["track"], path=POLICY)
    ep = WS.episode(seed, w20, h)
    r = WS.run("trackwf_fit", ep, False, physical=True, record=True)
    return r["trace"]


def qrot_np(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def samples(traces, cT):
    A, Y, S = [], [], []
    dt = B.CTRL_DT
    for tr in traces:
        X, Wd = tr[:, 1:20], tr[:, 24:27]
        x = X[1:-1]
        R = qrot_np(x[:, 6:10])
        a = (X[2:, 3:6] - X[:-2, 3:6]) / (2 * dt) + np.array([0.0, 9.81, 0.0])
        f = np.einsum("nji,nj->ni", R, a)
        vb = np.einsum("nji,nj->ni", R, x[:, 3:6] - Wd[1:-1])
        A.append(feat(vb, cT * x[:, 15:17] ** 2, x[:, 13:15]))
        Y.append(f[:, [0, 2]])
        S.append(np.linalg.norm(vb, axis=1))
    return np.concatenate(A), np.concatenate(Y), np.concatenate(S)


def write_record(path, name, values):
    data = open(path, "rb").read()
    out, o = bytearray(), 0
    while o < len(data):
        n = struct.unpack("<i", data[o:o + 4])[0]
        nm = data[o + 4:o + 4 + n].decode()
        c = struct.unpack("<i", data[o + 4 + n:o + 8 + n])[0]
        end = o + 8 + n + 8 * c
        if nm != name:
            out += data[o:end]
        o = end
    b = name.encode()
    v = np.asarray(values, "<f8")
    out += struct.pack("<i", len(b)) + b + struct.pack("<i", v.size) + v.tobytes()
    open(path, "wb").write(bytes(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2, help="per wind condition")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    conds = [(w, h) for w in (0.0, 2.0, 4.0, 6.0, 8.0) for h in (10.0, 40.0)]
    jobs = [(5000 + i, w, h) for (w, h) in conds for i in range(a.episodes)]
    with ProcessPoolExecutor(a.workers) as ex:
        traces = list(ex.map(_episode, jobs))
    # (JAX in the parent only after the pool: forking a process with JAX running deadlocks)
    from sim.flat_indi.phi_model import fit_flight
    from sim.mpc import fig8 as F
    from sim.mpc.plant import Plant
    cT = fit_flight(Plant(F.WING)).cT
    A, Y, S = samples(traces, cT)
    n = len(A)
    idx = np.random.default_rng(0).permutation(n)
    tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]
    coef = [np.linalg.lstsq(A[tr], Y[tr, k], rcond=None)[0] for k in range(2)]
    for k, ax in enumerate("xz"):
        res = Y[te, k] - A[te] @ coef[k]
        print(f"f{ax}: held-out residual std {res.std():.2f} m/s^2 (signal std {Y[te, k].std():.2f}), R^2 "
              f"{1 - res.var() / Y[te, k].var():.3f}")
        for lo, hi in ((0, 3), (3, 7), (7, 25)):
            s = (S[te] >= lo) & (S[te] < hi)
            if s.sum():
                print(f"   airspeed {lo}-{hi}: mean {res[s].mean():+.2f} std {res[s].std():.2f}")
    if a.write:
        vals = np.r_[coef[0], coef[1], cT]
        for p in DATS:
            write_record(p, "fmodel", vals)
        print("wrote fmodel into", DATS)


if __name__ == "__main__":
    main()
