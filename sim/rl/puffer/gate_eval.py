"""Fly a gate policy (or the tracking teacher) in PufferLib5's distillation env and score it:
crashes and gates per 10 s flown, gate miss (true position), speed, and the actions' 4-9 Hz /
9-30 Hz "shake".  Optionally saves the rollout (true state, actions, per-step outcomes) for
gate_analysis.py and gate_render.py.

    TAILSITTER_COURSES=~/code/PufferLib5/ocean/tailsitter/courses/test40.dat \\
      ~/code/PufferLib-tailsitter/.venv/bin/python -m sim.rl.puffer.gate_eval OUT.npz \\
        --lib ~/code/PufferLib5/ts_distill5/libdistill_wp_gpu.so --student POLICY.bin \\
        [--decim 2] [--w20-max 4] [--n 256 --steps 7500 --max-steps 3000] [--max-pos-err 1000] [--save 0]

(Run with PufferLib-tailsitter's venv, which has torch; set PYTHONPATH to this repo or run from it.)

- --lib: the distillation library (ocean/tailsitter/distill_wp_lib.c on the CPU or
  distill_wp_gpu.cu on the GPU).  Build it with the student's observation: -DWP_NOSPEED for a
  policy without gate speeds (42 inputs with the wind estimate), without for the 45-input one.
- --nstate: the floats dl_state writes per env -- 23 for builds from PufferLib5 bf0b7055 on (it
  added the course index), 22 before.  A mismatch overflows the buffer (the symptom: "illegal
  memory access" in the next CUDA call).
- --decim 2: the policy decides every 2 control steps (125 Hz), as the TS_GATE env trains it.
- --max-pos-err 1000: count only physical crashes (the env also ends an episode > max_pos_err
  from the planner's re-phased reference, which a policy faster than the planner outruns).
- The course file's planned states supply the mid-course starts (p_start_zero: the share of
  episodes from the course's start; p_hover: of those, the share from a pilot's hover).
"""

import argparse
import ctypes
import os
import sys

import numpy as np

P5 = os.path.expanduser(os.environ.get("TS_PUFFER5", "~/code/PufferLib5"))


def band(x, lo, hi, dt=0.004):
    """The rms of x (time, ...) in the lo..hi Hz band, averaged over the other axes."""
    x = x - x.mean(0)
    F = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], dt)
    F[(f < lo) | (f > hi)] = 0
    return float(np.fft.irfft(F, x.shape[0], axis=0).std(0).mean())


def main():
    sys.path.insert(0, P5)
    import torch
    import ts_distill_wp as D

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="the rollout's .npz (and the name in the printed line)")
    ap.add_argument("--who", default="student", choices=("student", "teacher"))
    ap.add_argument("--student", default=f"{P5}/ts_distill5/wp64w_sm30.bin")
    ap.add_argument("--teacher", default=f"{P5}/ts_logs/ft_westim_gen.bin")
    ap.add_argument("--lib", default=f"{P5}/ts_distill5/libdistill_wp_gpu.so")
    ap.add_argument("--nstate", type=int, default=23, help="floats per env from dl_state (23 from bf0b7055 on, else 22)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--max-steps", type=int, default=0, help="episode length in control steps (0: the rollout's)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--t-hidden", type=int, default=256)
    ap.add_argument("--decim", type=int, default=1, help="the policy decides every this many control steps")
    ap.add_argument("--lp", type=float, default=0.0, help="a first-order low-pass on the student's output (tau, s)")
    ap.add_argument("--w20-max", type=float, default=0.0)
    ap.add_argument("--p-start-zero", type=float, default=1.0)
    ap.add_argument("--p-hover", type=float, default=1.0)
    ap.add_argument("--course-mode", type=int, default=1)
    ap.add_argument("--wind-est", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ground", type=float, default=10.0)
    ap.add_argument("--ground-max", type=float, default=10.0)
    ap.add_argument("--max-pos-err", type=float, default=60.0)
    ap.add_argument("--s-act-el", type=float, default=45.0)
    ap.add_argument("--s-act-pwm", type=float, default=0.64)
    ap.add_argument("--act-el", type=float, default=29.334247056394815)
    ap.add_argument("--act-pwm", type=float, default=0.4286837081424892)
    ap.add_argument("--save", type=int, default=1)
    ap.add_argument("--save-obs", action="store_true", help="also save the student's observations (S, float16) for rollout_mcap")
    ap.add_argument("--save-perturb", action="store_true",
                    help="also save each env's randomization draws at the end (P: n x 19, distill_wp_gpu.cu dl_perturb)")
    ap.add_argument("--save-est", type=int, default=0,
                    help="every this many steps, save each env's truth and INS estimate (E: x[0:13], xe[0:13], wind "
                         "estimate, true wind; distill_wp_gpu.cu dl_est) -- the INS's errors in flight")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    # distill_wp_lib.c's config (ts_distill_wp.py's order)
    cfg = [1.0, a.p_start_zero, a.act_el, a.act_pwm, 1, 1.0, (a.max_steps or a.steps + 10), a.seed, a.ground,
           a.ground_max, a.max_pos_err, 1, 1, a.w20_max, 0.7, 10.0, 6.0, 8.0, 5.0, 0.1, 0.6, 1, 2.0, 0,
           a.s_act_el, a.s_act_pwm, a.course_mode, a.wind_est, a.p_hover, 6.0]
    dev = torch.device("cuda")
    env = D.Envs(a.lib, a.n, cfg)
    env.L.dl_state.argtypes = [ctypes.POINTER(ctypes.c_double)]
    T = D.MinGRUPolicy(env.n_tobs, 4, a.t_hidden, 2).to(dev)
    T.load_flat(np.fromfile(a.teacher, np.float32))
    St = D.MinGRUPolicy(env.n_obs, 4, a.hidden, 2).to(dev)
    St.load_flat(np.fromfile(a.student, np.float32))
    who = np.full(a.n, 1 if a.who == "teacher" else 0, np.int32)
    ht, hs = T.zero_state(a.n, dev), St.zero_state(a.n, dev)
    X = np.zeros((a.steps, a.n, a.nstate))
    A = np.zeros((a.steps, a.n, 4), np.float32)
    O = np.zeros((a.steps, a.n, 4), np.float32)
    S = np.zeros((a.steps, a.n, env.n_obs), np.float16) if a.save_obs else None
    st = np.zeros((a.n, a.nstate))
    filt = np.zeros((a.n, 4), np.float32)
    al = 1.0 if a.lp <= 0 else 1 - np.exp(-0.004 / a.lp)
    held = np.zeros((a.n, 4), np.float32)
    E = np.zeros((a.steps // a.save_est, a.n, 32), np.float32) if a.save_est else None
    eb = np.zeros((a.n, 32))
    if E is not None:
        env.L.dl_est.argtypes = [ctypes.POINTER(ctypes.c_double)]
    with torch.no_grad():
        for k in range(a.steps):
            to, so = env.obs()
            if S is not None:
                S[k] = so
            mt, _, ht = T.step(torch.as_tensor(to, device=dev), ht)
            if k % a.decim == 0:
                ms, _, hs = St.step(torch.as_tensor(so, device=dev), hs)
                held = torch.tanh(ms).cpu().numpy()
            at, as_ = torch.tanh(mt).cpu().numpy(), held.copy()
            lab = env.targets(at)                      # the teacher's input in the student's action space
            filt += al * (as_ - filt)
            as_ = filt.copy()
            A[k] = as_ if a.who == "student" else lab
            out = env.step(as_, at, who)
            O[k] = out
            dn = torch.as_tensor(out[:, 0] > 0, device=dev)
            if dn.any():                               # a new episode: zero its recurrent states
                keep = (~dn).float()[None, :, None]
                ht, hs = ht * keep, hs * keep
            env.L.dl_state(st.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            X[k] = st
            if E is not None and k % a.save_est == 0 and k // a.save_est < len(E):
                env.L.dl_est(eb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                E[k // a.save_est] = eb
    extra = {"S": S} if S is not None else {}
    if E is not None:
        extra["E"] = E
    if a.save_perturb:
        Pd = np.zeros((a.n, 19))
        env.L.dl_perturb.argtypes = [ctypes.POINTER(ctypes.c_double)]
        env.L.dl_perturb(Pd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        extra["P"] = Pd
    if a.save:
        np.savez_compressed(a.out, X=X, A=A, O=O, **extra)
    d, g = O[:, :, 0] > 0, O[:, :, 2] > 0
    e = O[:, :, 3][g] if g.any() else np.array([np.nan])
    t10 = a.steps * a.n * 0.004 / 10
    k = min(1250, a.steps // 2)                        # skip the first 5 s for the rates of motion
    sp = np.linalg.norm(X[k:, :, 3:6], axis=2)
    print(f"{os.path.basename(a.out)}: crashes/10s {O[:, :, 1][d].sum() / t10:.4f} gates/10s {g.sum() / t10:.2f} "
          f"err med {np.nanmedian(e):.2f} mean {np.nanmean(e):.2f} >2m {np.mean(e > 2) * 100:.0f}% | speed med {np.median(sp):.2f} | "
          f"shake 4-9Hz el {band(A[k:, :, :2], 4, 9):.3f} pwm {band(A[k:, :, 2:], 4, 9):.3f}  "
          f"9-30Hz el {band(A[k:, :, :2], 9, 30):.3f} pwm {band(A[k:, :, 2:], 9, 30):.3f}", flush=True)


if __name__ == "__main__":
    main()
