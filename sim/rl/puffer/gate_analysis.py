"""Analyses of a rollout saved by gate_eval.py (X: true state + next gate + reference index +
tick [+ course]; A: actions; O: done, crashed, gate crossed, crossing miss -- per control step).

    PYTHONPATH=. uv run python -m sim.rl.puffer.gate_analysis finish ROLL.npz ...
    PYTHONPATH=. uv run python -m sim.rl.puffer.gate_analysis attitude ROLL.npz ...
    PYTHONPATH=. uv run python -m sim.rl.puffer.gate_analysis reward ROLL.npz ... --courses COURSES.dat
    PYTHONPATH=. uv run python -m sim.rl.puffer.gate_analysis crashes ROLL.npz --courses COURSES.dat

- finish: full courses flown from the start hover (gate_eval --p-start-zero 1 --p-hover 0, long
  episodes): back within 2 m of the start/finish, and how far / fast in the last 5 s.
- attitude: speed, nose pitch, wing-borne share (nose < 35 deg), sideslip, actions' shake.  Body
  axes as plant.h: x nose, y right wing, z belly; world y up.
- reward: the TS_GATE reward (tailsitter.cu) recomputed per control step, by component (needs
  the course index: gate_eval --nstate 23).  Weights by flag, defaults the first gate runs'
  (bonus only); --bonus-m 2 --miss-cap 3 for the current hit/miss term.
- hold: a held finish (a hover-to-hover course, the finish test's rollout): from the crossing of
  the last gate on, the distance from the finish, height below it and speed by time since, and
  the crashes in each window (crash sites lumps these in with the return to the start).
- crashes: where crashes happen -- the approach (gates 1-2), the return to the start (last 2),
  or the loop -- and the speed at impact.
"""

import argparse
import os

import numpy as np

DT = 0.004


def qrot(q):
    """R (world <- body) of quaternions q (..., 4: w, x, y, z), plant.h's ts_qrot."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def band(a, lo, hi):
    a = a - a.mean(0)
    F = np.fft.rfft(a, axis=0)
    f = np.fft.rfftfreq(a.shape[0], DT)
    F[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, a.shape[0], axis=0).std(0).mean()


def courses(path):
    from sim.rl.puffer.sitl_flight import records
    R = records(os.path.expanduser(path))
    n = int(R["n_courses"][0])
    # course index 0 is tailsitter.dat's lap, then the file's courses (ts_wp.h wp_load_all)
    return {c: R[f"c{c - 1}_wp"].reshape(-1, 3) for c in range(1, n + 1)}


def finish(path):
    z = np.load(path)
    X, O = z["X"], z["O"]
    p = X[:, :, 0:3]
    sp = np.linalg.norm(X[:, :, 3:6], axis=2)
    g = X[:, :, 19].astype(int)
    crashed, reset = (O[:, :, 1] > 0).any(0), (O[:, :, 0] > 0).any(0)
    ok = ~reset
    last5 = slice(-int(5 / DT), None)
    d5 = np.linalg.norm(p[last5] - p[0][None], axis=2).max(0)
    s5 = sp[last5].mean(0)
    r = np.linalg.norm(p - p[0][None], axis=2)
    near = np.maximum.accumulate(r > 10, axis=0) & (r < 2)
    t_back = np.where(near.any(0), near.argmax(0) * DT, np.nan)
    print(f"{os.path.basename(path)}: {ok.sum()}/{len(ok)} envs without reset (crashes {crashed.sum()}); of those: back within "
          f"2 m of the finish {np.isfinite(t_back[ok]).mean() * 100:.0f}% (median t {np.nanmedian(t_back[ok]):.0f} s); final 5 s: max "
          f"distance from the finish median {np.median(d5[ok]):.1f} m (p90 {np.percentile(d5[ok], 90):.1f}), mean speed median "
          f"{np.median(s5[ok]):.2f} m/s; final gate index median {np.median(g[-1][ok]):.0f}")


def attitude(path, skip=5.0):
    z = np.load(path)
    X, A = z["X"], z["A"]
    k = int(skip / DT)
    R = qrot(X[k:, :, 6:10])
    nose = np.degrees(np.arcsin(np.clip(R[..., 1, 0], -1, 1)))
    v = X[k:, :, 3:6]
    sp = np.linalg.norm(v, axis=2)
    vb = np.einsum("...ji,...j->...i", R, v)           # velocity in the body
    fast = sp > 4
    beta = np.degrees(np.arcsin(np.clip(vb[..., 1] / np.maximum(sp, 1e-3), -1, 1)))
    alpha = np.degrees(np.arctan2(vb[..., 2], vb[..., 0]))
    print(f"{os.path.basename(path)}: speed med {np.median(sp):.2f}; nose pitch med {np.median(nose):+.1f} deg, > 60 deg "
          f"{np.mean(nose > 60) * 100:.0f}%, wing-borne (< 35) {np.mean(nose < 35) * 100:.0f}%; above 4 m/s: |sideslip| med "
          f"{np.median(np.abs(beta[fast])):.0f} deg, angle of attack med {np.median(alpha[fast]):+.0f} deg; shake 4-9 Hz el "
          f"{band(A[k:, :, :2], 4, 9):.3f} pwm {band(A[k:, :, 2:], 4, 9):.3f}, 1-4 Hz el {band(A[k:, :, :2], 1, 4):.3f} "
          f"pwm {band(A[k:, :, 2:], 1, 4):.3f}")


def reward(path, WS, w_pos, w_alive, crash, w_rate, w_da, bonus_m, miss_cap=0.0):
    z = np.load(path)
    X, A, O = z["X"], z["A"], z["O"]
    assert X.shape[2] >= 23, "the reward needs the course index: gate_eval --nstate 23"
    T, n = X.shape[:2]
    comp = dict(progress=0.0, bonus=0.0, crash=0.0, rate=0.0, da=0.0)
    rets, cur, lens, L = [], np.zeros(n), [], np.zeros(n)
    crashes = gates = 0
    start = np.ones(n, bool)
    for k in range(1, T):
        done, cr = O[k, :, 0] > 0, O[k, :, 1] > 0
        g, c = X[k - 1, :, 19].astype(int), X[k - 1, :, 22].astype(int)
        Wg = np.array([WS[ci][gi] for ci, gi in zip(c, g)])
        prog = w_pos * (np.linalg.norm(X[k - 1, :, 0:3] - Wg, axis=1) - np.linalg.norm(X[k, :, 0:3] - Wg, axis=1))
        rate = w_rate * (X[k, :, 10:13] ** 2).sum(1)
        da = w_da * ((A[k] - A[k - 1]) ** 2).sum(1)
        adv = X[k, :, 19].astype(int) != g
        err = np.where(O[k, :, 2] > 0, O[k, :, 3], 2.0)
        bon = np.where(adv, w_alive * np.maximum(1 - err / bonus_m, -miss_cap), 0.0)
        live = ~done & ~start
        r = np.where(live, prog + bon - rate - da, 0.0) + np.where(done & cr, -crash, 0.0)
        comp["progress"] += prog[live].sum()
        comp["bonus"] += bon[live].sum()
        comp["rate"] -= rate[live].sum()
        comp["da"] -= da[live].sum()
        comp["crash"] -= crash * (done & cr).sum()
        crashes += (done & cr).sum()
        gates += adv[live].sum()
        cur += r
        L += 1
        for e in np.where(done)[0]:
            rets.append(cur[e]); lens.append(L[e] * DT); cur[e] = 0; L[e] = 0
        start = done
    per10 = lambda v: v / (T * n * DT) * 10
    print(f"{os.path.basename(path)}: {len(rets)} episodes ended ({crashes} crashes); return per 10 s flown "
          f"{per10(sum(comp.values())):+.2f} [progress {per10(comp['progress']):+.2f}, gate bonus {per10(comp['bonus']):+.2f}, "
          f"crash {per10(comp['crash']):+.2f}, rate {per10(comp['rate']):+.3f}, da {per10(comp['da']):+.3f}]; gates/10 s {per10(gates):.2f}")
    if rets:
        rets, lens = np.array(rets), np.array(lens)
        full = lens > lens.max() - 0.5
        print(f"   ended episodes: return mean {rets.mean():.2f} (median {np.median(rets):.2f}), length mean {lens.mean():.1f} s; "
              f"full-length {full.mean() * 100:.0f}% with return mean {rets[full].mean():.2f}")


def hold(path, WS=None, windows=((2, 10), (10, 20), (20, 40), (40, 80))):
    z = np.load(path)
    X, O = z["X"], z["O"]
    g = X[:, :, 19].astype(int)
    T, n = g.shape
    stats = {w: [] for w in windows}
    crash = {w: 0 for w in windows}
    alive = {w: 0 for w in windows}
    held = pre = 0
    for e in range(n):
        end = np.where(O[:, e, 0] > 0)[0]
        kend = end[0] if len(end) else T
        crashed = len(end) > 0 and O[end[0], e, 1] > 0
        gl = g[:kend, e].max()
        fin = np.where((O[:kend, e, 2] > 0) & (g[:kend, e] == gl))[0]     # crossings of the last gate reached
        if not len(fin) or gl < 3:
            pre += crashed
            continue
        held += 1
        k0 = fin[0]
        # the finish: the course's last waypoint (--courses), else where its plane was crossed
        F = WS[int(X[k0, e, 22])][gl] if WS is not None else X[k0, e, 0:3]
        for a, b in windows:
            ka, kb = k0 + int(a / DT), min(k0 + int(b / DT), kend)
            if ka >= kend:
                continue
            alive[(a, b)] += 1
            d = np.linalg.norm(X[ka:kb, e, 0:3] - F, axis=1)
            stats[(a, b)].append((np.median(d), np.median(F[1] - X[ka:kb, e, 1]), np.median(np.linalg.norm(X[ka:kb, e, 3:6], axis=1))))
            if crashed and kend < k0 + int(b / DT):
                crash[(a, b)] += 1
    print(f"{os.path.basename(path)}: {held}/{n} crossed the finish ({pre} crashed before it); after the crossing, per window "
          f"(medians over envs of the window's median): distance, height below, speed, crashes / envs flying")
    for w in windows:
        s_ = np.array(stats[w]) if stats[w] else np.full((1, 3), np.nan)
        print(f"   {w[0]:2d}-{w[1]:2d} s: {np.median(s_[:, 0]):4.1f} m, {np.median(s_[:, 1]):+4.1f} m, {np.median(s_[:, 2]):4.1f} m/s; "
              f"crashes {crash[w]}/{alive[w]}")


def crash_sites(path, WS):
    z = np.load(path)
    X, O = z["X"], z["O"]
    assert X.shape[2] >= 23, "needs the course index: gate_eval --nstate 23"
    rows = []
    for k, e in zip(*np.where((O[:, :, 0] > 0) & (O[:, :, 1] > 0))):
        c, g = int(X[k - 1, e, 22]), int(X[k - 1, e, 19])
        rows.append((g, len(WS[c]), np.linalg.norm(X[k - 1, e, 3:6])))
    print(f"{os.path.basename(path)}: {len(rows)} crashes")
    if not rows:
        return
    rows = np.array(rows)
    g, n = rows[:, 0], rows[:, 1]
    lab = np.where(g <= 2, "approach (gates 1-2)", np.where(g >= n - 2, "return to the start (last 2)", "loop"))
    for name in np.unique(lab):
        m = lab == name
        print(f"   {name}: {m.sum()}, speed at the crash median {np.median(rows[m, 2]):.1f} m/s")


def hover(path, WS, windows=((0, 5), (5, 15), (15, 30)), within=2.0):
    """A hover-only rollout (distill lib built with DL_HOLD_START: every episode starts near its
    course's finish, held): per env's first episode, the distance from the finish, height below it,
    speed, the elevons' symmetric wobble by window; the share crashed; the time to settle within 2 m."""
    z = np.load(path)
    X, O, A = z["X"], z["O"], z["A"]
    stats = {w: [] for w in windows}
    crashed, settle, n = 0, [], X.shape[1]
    for e in range(n):
        end = np.where(O[:, e, 0] > 0)[0]
        k1 = end[0] if len(end) else len(X)
        cr = len(end) > 0 and O[end[0], e, 1] > 0
        crashed += cr
        F = WS[int(X[0, e, 22])][-1]
        d = np.linalg.norm(X[:k1, e, 0:3] - F, axis=1)
        inside = np.where(d < within)[0]
        settle.append(inside[0] * DT if len(inside) else np.inf)
        for (a, b) in windows:
            ka, kb = int(a / DT), min(int(b / DT), k1)
            if kb - ka < 50:
                continue
            sym = 0.5 * (A[ka:kb, e, 0] + A[ka:kb, e, 1])
            stats[(a, b)].append((np.median(d[ka:kb]), np.percentile(d[ka:kb], 90), np.median(F[1] - X[ka:kb, e, 1]),
                                  np.median(np.linalg.norm(X[ka:kb, e, 3:6], axis=1)), sym.std()))
    settle = np.array(settle)
    print(f"{os.path.basename(path)}: {n} envs; crashed {crashed} ({100 * crashed / n:.1f}%); within {within:.0f} m by "
          f"median {np.median(settle):.1f} s, never {np.mean(~np.isfinite(settle)):.0%}")
    for (a, b), v in stats.items():
        if v:
            v = np.array(v)
            print(f"    {a:2d}-{b:2d} s: distance {np.median(v[:, 0]):.2f} m (p90 env {np.percentile(v[:, 0], 90):.2f}), "
                  f"height below {np.median(v[:, 2]):+.2f} m, speed {np.median(v[:, 3]):.2f} m/s, elevon wobble sd {np.median(v[:, 4]):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("finish", "attitude", "reward", "crashes", "hold", "hover"))
    ap.add_argument("rollouts", nargs="+")
    ap.add_argument("--courses", help="the course file the rollout flew (reward, crashes)")
    ap.add_argument("--w-pos", type=float, default=0.1, help="progress per m")
    ap.add_argument("--w-alive", type=float, default=1.0, help="gate bonus")
    ap.add_argument("--crash-penalty", type=float, default=2.0)
    ap.add_argument("--w-rate", type=float, default=0.001)
    ap.add_argument("--w-da", type=float, default=0.02)
    ap.add_argument("--bonus-m", type=float, default=4.0, help="the bonus falls to 0 at this miss (TS_GATE: 2 from 8de34392)")
    ap.add_argument("--miss-cap", type=float, default=0.0, help="the miss penalty's cap, x w_alive (0: a bonus only, as before "
                    "2026-12-12; TS_GATE now 3: w_alive * max(1 - d / bonus_m, -3))")
    a = ap.parse_args()
    WS = courses(a.courses) if a.what in ("reward", "crashes", "hover") or (a.what == "hold" and a.courses) else None
    for f in a.rollouts:
        if a.what == "finish":
            finish(f)
        elif a.what == "attitude":
            attitude(f)
        elif a.what == "hold":
            hold(f, WS)
        elif a.what == "hover":
            hover(f, WS)
        elif a.what == "reward":
            reward(f, WS, a.w_pos, a.w_alive, a.crash_penalty, a.w_rate, a.w_da, a.bonus_m, a.miss_cap)
        else:
            crash_sites(f, WS)


if __name__ == "__main__":
    main()
