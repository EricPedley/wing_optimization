"""FPV cruisers with ordinary-looking planforms, shaped by hand.

The searches of airfoil.fpv_cruiser score only the flight, and their best wings
look odd: the elevon kinked at the break, a tip longer than the break, the
motors on a steeply swept panel.  Here the looks are constraints (taste), a
person picks the layout and the start, and a local solver does the trimming.

It is cheap enough for a laptop, with no gradient to compile:
  - the cruise speed is a design variable, and covering 10 km at it on the cell
    is a constraint.  fpv_cruiser's 10 km time falls off a cliff where no speed
    makes the distance; this has no cliff, and one cruise solve, not 17.
  - every constraint is its signed margin (<= 0 met), not 0 when met, so the
    solver sees one coming, and its multiplier says what it costs in speed.
  - sequential linear programming on finite differences (solve).

``relax`` moves limits: {constraint: how far over its limit it may go}, in the
constraint's own units (a fraction of the limit, mostly; airfoil.explain).

    uv run python -m airfoil.fpv_shape START.json --out OUT.json [--set x=..]
"""

import argparse
import json
import os
import time
import types

# a batch is spread over the cores (before JAX starts)
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=6")
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linprog

from airfoil import airfoil_model as am
from airfoil import fpv_cruiser as fc
from airfoil import lateral, play

NAMES = list(am.DESIGN_VARS)
IX = {n: i for i, n in enumerate(NAMES)}

# --- What counts as ordinary-looking ------------------------------------------
TASTE = {
    "motor_sweep": 20.0,        # deg, most leading-edge sweep of the panel the motors are on
    "tip_ratio": 0.90,          # tip chord over break chord, at most
    "break_y": 0.050,           # m, the centre section ends by here
    "twist": 6.0,               # deg, most incidence change from one section to the next
    "nose": 0.040,              # m, the centre's nose ahead of the wing's leading edge, at most
    "step": 0.005,              # m, the wing's root above or below the centre's, at most
    "dihedral": 8.0,            # deg, either way, outer panel
}

# Limits that stand in for something another check measures directly, moved to
# where that check takes over (airfoil/fpv/README.md, "Ordinary-looking").
RELAX = {
    "outer_stall": 1.0,             # tips stall no earlier than the rest: was 1 deg later
    "max_thickness_ratio": 0.25,    # 15%: was 12%; the drag and the stall both see thickness
    "hover_trim": 1.0,              # 4 deg: was 2; "hover_budget" holds what it was protecting
                                    # (6-8 deg bought under 0.1 m/s)
    "full_throw": 0.34,             # 30 deg left after trim: was 45, which a hinge servo's 45
                                    # met only with no trim at all.  Not dropped: without it
                                    # the pushrod wings settle for 12 deg
    "trim_deflection": 0.5,         # 15 deg at the slow reference cruise; the drag sees it
}


class _Signed:
    """jax.numpy, but maximum(0.0, x) is x."""

    def __getattr__(self, name):
        return getattr(jnp, name)

    @staticmethod
    def maximum(a, b):
        return b if isinstance(a, float) and a == 0.0 else jnp.maximum(a, b)


def _signed(f, **over):
    """``f`` with its hinges taken off, everything it calls left alone."""
    scale = lambda lim: jnp.maximum(jnp.abs(lim), 1e-9)
    names = dict(f.__globals__, jnp=_Signed(),
                 _excess=lambda v, lim: (v - lim) / scale(lim),
                 _shortfall=lambda v, lim: (lim - v) / scale(lim), **over)
    return types.FunctionType(f.__code__, names, f.__name__, f.__defaults__)


def taste(g, pf):
    """How far each looks rule is broken (<= 0 kept), and the shape's numbers."""
    y_b = pf.f[2] * 0.5 * pf.span
    le_out = am.pf_panel_sweeps(pf, 0.0)[1]
    ends = jnp.stack([g["elevon_inboard_y"], g["elevon_outboard_y"]])
    hx = am.hinge_line_at(g, pf, ends[1])[0] - am.hinge_line_at(g, pf, ends[0])[0]
    s0, s1 = (am.pf_at(pf, y / (0.5 * pf.span)) for y in (ends[0], ends[1]))
    ce0, ce1 = (1.0 - g["x_hinge"]) * s0.chord, (1.0 - g["x_hinge_out"]) * s1.chord
    # the elevon's inboard end is square to its hinge: its aft corner is this far in
    corner = ends[0] - jnp.maximum(hx, 0.0) / (ends[1] - ends[0]) * ce0
    dih = jnp.degrees(jnp.arctan2(pf.z[3] - pf.z[2], 0.5 * pf.span - y_b))
    mm = 1e3
    return {
        "chords_shrink": (pf.chord[2] - pf.chord[1]) * mm,
        "tip_shortest": (pf.chord[3] - TASTE["tip_ratio"] * pf.chord[2]) * mm,
        "break_te": (pf.le[2] + pf.chord[2] - pf.le[1] - pf.chord[1]) * mm,
        "elevon_unkinked": (y_b - corner) * mm,
        "elevon_taper": (ce1 - ce0) * mm,
        "motor_sweep": (le_out - TASTE["motor_sweep"]) / 5.0,
        "motor_on_outer": (y_b - g["motor_y"]) * mm,
        "centre_narrow": (y_b - TASTE["break_y"]) * mm,
        "nose": (pf.le[2] - pf.le[1] - TASTE["nose"]) * mm,
        "step": (jnp.abs(pf.z[2] - pf.z[1]) - TASTE["step"]) * mm,
        "twist_in": (jnp.abs(pf.inc[2] - pf.inc[1]) - TASTE["twist"]) / 2.0,
        "twist_out": (jnp.abs(pf.inc[3] - pf.inc[2]) - TASTE["twist"]) / 2.0,
        "dihedral": (jnp.abs(dih) - TASTE["dihedral"]) / 5.0,
    }


def wake_drag(w, s, q):
    """The drag of making the lift, N, from the wake far behind (Trefftz
    plane): the energy each strip's trailing vortices leave there, never
    negative.  The strip model adds up forces on the wing instead, and on a
    long nose standing off the wing's plane that sum goes negative: -0.1 N,
    free thrust, which is what a search finds first."""
    n = s["y"].shape[0]
    gam = q["gam"].reshape(n, -1).sum(1)
    a, b = (s[k].reshape(n, -1, 3)[:, 0, 1:] for k in ("vlm_ma", "vlm_mb"))
    seg = b - a
    ds = jnp.linalg.norm(seg, axis=1)
    normal = jnp.stack([-seg[:, 1], seg[:, 0]], 1) / ds[:, None]

    def swirl(x):
        d = 0.5 * (a + b)[:, None] - x[None]
        return (jnp.stack([-d[..., 1], d[..., 0]], -1)
                / (2.0 * jnp.pi * jnp.sum(d * d, -1))[..., None])
    down = jnp.sum((swirl(a) - swirl(b)) * normal[:, None], -1) @ gam
    return jnp.abs(0.5 * 1.225 * jnp.sum(gam * down * ds))


def cruise(p, v, g=None, r=None):
    """aero3d.cruise at ``v``, its drag of lift no less than wake_drag."""
    from airfoil import aero3d
    from sim import powertrain as pt, wing_jax
    g = am.unpack(p) if g is None else g
    r = am.evaluate(p) if r is None else r
    w = lateral.strip_wing(am, g, r)
    s = wing_jax.strips(w)
    cr = aero3d.cruise(am, w, s, r["mass"], v)
    vel, e = wing_jax.wind(v, cr["alpha"], 0.0), jnp.stack([cr["elevon"]] * 2)
    bare = dict(w, cd0=0.0, parasite_cda=0.0, flap_drag_k=0.0)
    lifting = -jnp.dot(wing_jax.forces_moments(bare, s, vel, jnp.zeros(3), e)[0], vel) / v
    wake = wake_drag(w, s, wing_jax.flow(w, s, vel, jnp.zeros(3), e, jnp.zeros(2)))
    drag = cr["drag"] + jnp.maximum(0.0, wake - lifting)
    return dict(cr, drag=drag, power=pt.electrical_power(drag, v, xp=jnp), lifting=lifting, wake=wake)


def evaluate(z):
    """``z``: the design vector, then the cruise speed.  Every margin."""
    from sim import powertrain as pt
    p, v = z[:-1], z[-1]
    g = am.unpack(p)
    pf = am.planform_of(g)
    r = am.evaluate(p)
    lat = am.lateral_evaluate(p, r)
    lat_signed = types.SimpleNamespace(**{**vars(lateral), "constraints": _signed(lateral.constraints)})
    c = dict(_signed(am.constraints, lateral=lat_signed,
                     winglet_constraints=_signed(am.winglet_constraints))(p, _r=r, _lat=lat))
    # sums of hinges: the worst of them instead
    c["hinge_inside"] = jnp.maximum(am.HINGE_COVER - r["hinge_cover"][0],
                                    am.HINGE_COVER_SPAN - r["hinge_cover"][1]) / 0.001
    if am.VTX_MASS:
        c["vtx_fit"] = jnp.max(jnp.stack([-s for s in r["vtx_slack"].values()])) / 0.001
    # the hover's own sum: what recovery needs on top of what trim takes
    c["hover_budget"] = (r["delta_req"] + jnp.abs(lat["eta_hover"])
                         - jnp.minimum(r["delta_geom"], r["delta_force"])) / am.ELEVON_THROW_DEG

    cr = cruise(p, v, g, r)
    avail = 2.0 * pt.full_throttle_thrust(v, fc.V_END, xp=jnp)
    st = {"airspeed": jnp.full(3, v), "alpha": jnp.full(3, cr["alpha"]),
          "beta": jnp.array([0.0, 10.0, -10.0]), "thrust": jnp.full(3, 0.5 * cr["drag"])}
    m_pitch = jnp.min(lateral.envelope_pitch(am, g, r, st))
    m_lat = jnp.min(lateral.envelope_lateral(am, g, r, st))
    c.update(
        energy=fc.DISTANCE / v * cr["power"] / fc.USABLE_ENERGY - 1.0,
        thrust=cr["drag"] / avail - 1.0,
        trims_level=(cr["trim_residual"] - 0.5 * fc.TRIM_TOL) * 10.0,
        fast_trim=(jnp.abs(cr["elevon"]) - am.MAX_TRIM_DEFLECTION) / am.MAX_TRIM_DEFLECTION,
        fast_pitch_poles=1.0 - m_pitch / lateral.CL_MIN_POLE_RATE,
        fast_lateral_poles=1.0 - m_lat / lateral.CL_LAT_MIN_RATE)
    look = {"look_" + k: q for k, q in taste(g, pf).items()}
    info = {"mass_g": 1e3 * r["mass"], "area_cm2": 1e4 * r["area"], "v_stall": r["v_stall"],
            "static_margin": 100.0 * r["static_margin"], "elevon": cr["elevon"], "alpha": cr["alpha"],
            "hover_trim": lat["eta_hover"], "delta_req": r["delta_req"], "power": cr["power"], "drag": cr["drag"],
            "lifting": cr["lifting"], "wake": cr["wake"],
            "outer_stall": lat["outer_stall_margin"], "stall_break": lat["stall_break_arm"],
            "roll_ratio": lat["roll_ratio"], "max_tc": r["max_tc"],
            "le_sweep": am.pf_panel_sweeps(pf, 0.0)[1], "break_y_mm": pf.f[2] * 500.0 * pf.span}
    return {"c": {k: jnp.clip(jnp.nan_to_num(jnp.asarray(q, float), nan=50.0), -5.0, 50.0)
                  for k, q in {**c, **look}.items()}, "info": info}


class Shaper:
    """One set of options, compiled for a batch."""

    def __init__(self, config, each=8):
        play._apply(config)
        self.config, self.cores = config, jax.local_device_count()
        self.batch = each * self.cores
        z = jnp.zeros((self.cores, each, len(NAMES) + 1))
        f = jax.pmap(jax.vmap(evaluate))
        self.keys = sorted(jax.eval_shape(evaluate, z[0, 0])["c"])
        self._f = f.lower(z).compile()
        from airfoil.optimize import BOUNDS
        b = np.array([BOUNDS[n] for n in NAMES] + [(8.0, 25.0)], float)
        self.lo, self.hi = b[:, 0].copy(), b[:, 1].copy()
        # the variables a wing without a pushrod has no use for
        inert = [n for n in NAMES if self.lo[IX[n]] == self.hi[IX[n]]]
        if am.DIRECT_DRIVE:
            inert += ["servo_height", "servo_rod_dy", "servo_chord_frac", "servo_span_frac",
                      "flap_x_mm", "flap_y_mm"]
        self.free = np.array([i for i in range(len(b)) if i == len(NAMES) or NAMES[i] not in inert])
        # some width to the shoulder between the centre and the wing: with none,
        # the outline jumps there
        self.lo[IX["break_frac"]] = 0.03
        self.scale = np.array([0.05 * (h - l) for l, h in b])
        self.scale[-1] = 0.5

    def bound(self, **limits):
        for n, (l, h) in limits.items():
            self.lo[IX[n]], self.hi[IX[n]] = l, h

    def __call__(self, Z):
        """(constraints, info) of each row."""
        Z = np.atleast_2d(Z)
        C, info = [], []
        for i in range(0, len(Z), self.batch):
            part = Z[i:i + self.batch]
            full = np.vstack([part, np.repeat(part[-1:], self.batch - len(part), 0)])
            q = self._f(full.reshape(self.cores, -1, full.shape[1]))
            q = jax.tree.map(lambda a: np.asarray(a).reshape(self.batch), q)
            C.append(np.stack([q["c"][k] for k in self.keys], 1)[:len(part)])
            info += [{k: float(a[j]) for k, a in q["info"].items()} for j in range(len(part))]
        return np.vstack(C).astype(float), info

    def solve(self, z, relax=RELAX, drop=(), iters=80, seconds=110.0, mu=6.0, log=True):
        """Fly faster within the constraints from ``z``; (z, constraints, info,
        multipliers: m/s lost per unit each limit is tightened).

        The energy always binds, so it is not left to the penalty, along whose
        edge the steps would zigzag: the speed is whatever just spends the
        cell, and the steps are taken in the shape."""
        t0 = time.time()
        z = np.clip(np.array(z, float), self.lo, self.hi)
        room = np.array([relax.get(k, 0.0) + (1e3 if k in drop else 0.0) for k in self.keys])
        e = self.keys.index("energy")
        room[e] = 1e3
        m, n = len(self.keys), len(self.free) - 1
        shape = self.free[:-1]
        per_v = 0.15                                    # energy's share per m/s, until measured
        # the speed it would reach, and how much the rest is broken
        merit = lambda z, c: -(z[-1] - c[e] / per_v) + mu * np.sum(np.maximum(0.0, c - room))

        def spend(z, c, info):
            """Put the speed where the energy runs out."""
            for _ in range(4):
                if abs(c[e]) < 2e-4:
                    break
                z = z.copy()
                z[-1] = np.clip(z[-1] - np.clip(c[e] / per_v, -0.8, 0.8), self.lo[-1], self.hi[-1])
                (c,), (info,) = self(z[None])
            return z, c, info
        z, c, info = spend(z, *(q[0] for q in self(z[None])))
        radius, last, J = 0.5, np.zeros(len(z)), None
        stuck, reach = 0, (0.02, 0.15, 0.5)
        cost = lambda J: np.concatenate([J[e] / per_v, np.full(m, mu)])
        box = lambda rad: ([(min(max(-rad, l), 0.0), max(min(rad, u), 0.0)) for l, u in
                            zip((self.lo - z)[shape] / self.scale[shape],
                                (self.hi - z)[shape] / self.scale[shape])] + [(0.0, None)] * m)
        lp = lambda rad: linprog(cost(J), np.hstack([J, -np.eye(m)]), room - c, bounds=box(rad),
                                 method="highs")
        for it in range(iters):
            if time.time() - t0 > seconds:
                break
            if radius < 0.02:
                # stuck on a kink (a worst-of-several constraint changing
                # hands): slopes over a longer stretch see both sides of it
                stuck += 1
                if stuck > 2 * len(reach):
                    break
                radius = 0.3
            h = reach[stuck % len(reach)]
            D = np.zeros((n, len(z)))
            D[np.arange(n), shape] = h * self.scale[shape]
            up, dn = np.minimum(z + D, self.hi), np.maximum(z - D, self.lo)
            dv = np.zeros((1, len(z)))
            dv[0, -1] = 0.05
            C, _ = self(np.vstack([up, dn, z + dv]))
            per_v = max((C[-1, e] - c[e]) / 0.05, 0.03)
            du = (up - dn)[np.arange(n), shape] / self.scale[shape]
            J = ((C[:n] - C[n:2 * n]) / np.maximum(du, 1e-12)[:, None]).T
            J[:, du < 1e-9] = 0.0
            best, trial = merit(z, c), []
            for rad in (2.0 * radius, radius, 0.4 * radius, 0.15 * radius):
                s = lp(rad)
                if s.x is None:
                    continue
                step = np.zeros(len(z))
                step[shape] = s.x[:n] * self.scale[shape]
                # carry on the way it has been going, too: the steps zigzag
                trial += [(rad, np.clip(z + step + k * last, self.lo, self.hi)) for k in (0.0, 0.5, 1.5)]
            if not trial:
                radius *= 0.3
                continue
            C, I = self(np.array([t[1] for t in trial]))
            M = [merit(t[1], cc) for t, cc in zip(trial, C)]
            k = int(np.nanargmin(M))
            if M[k] < best - 1e-4:
                stuck -= stuck > 0 and M[k] < best - 5e-3
                radius, last = min(trial[k][0], 2.0), trial[k][1] - z
                last[-1] = 0.0
                z, c, info = spend(trial[k][1], C[k], I[k])
            else:
                radius, last = 0.15 * radius, 0.0 * last
            if log and it % 5 == 0:
                print(f"  {it:3d} {time.time() - t0:5.0f}s V {z[-1]:6.3f} short "
                      f"{np.sum(np.maximum(0, c - room)):7.3f} radius {radius:.3f}", flush=True)
        price = {}
        if J is not None:
            s = lp(0.3)
            if s.x is not None:
                price = {k: float(-l) for k, l in zip(self.keys, s.ineqlin.marginals) if -l > 1e-3}
        return z, dict(zip(self.keys, c)), info, price


def start(path, v=13.0, **over):
    x, config = play.load(path)
    x = np.array(x, float)
    for k, val in over.items():
        x[IX[k]] = val
    return np.append(x, v), config


def report(z, c, info, price, relax=RELAX):
    print(f"V {z[-1]:.2f} m/s = {fc.DISTANCE / z[-1] / 60:.2f} min for {fc.DISTANCE / 1e3:g} km   "
          + "  ".join(f"{k} {v:.3g}" for k, v in info.items()))
    bad = {k: round(v - relax.get(k, 0.0), 3) for k, v in c.items() if v - relax.get(k, 0.0) > 2e-3}
    old = {k: round(v, 3) for k, v in c.items() if v > 2e-3 and relax.get(k, 0.0)}
    print("  broken:", bad or "nothing", "  past the old limits:", old or "nothing")
    print("  prices:", {k: round(v, 3) for k, v in sorted(price.items(), key=lambda q: -q[1])[:14]})
    print("  " + " ".join(f"{n}={z[IX[n]]:.4g}" for n in NAMES))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("start")
    ap.add_argument("--out", help="a list of the designs solved, to look at or go on from")
    ap.add_argument("--set", nargs="*", default=[], metavar="VAR=VALUE")
    ap.add_argument("--seconds", type=float, default=80.0)
    ap.add_argument("--old-limits", action="store_true", help="without RELAX")
    args = ap.parse_args()
    z, config = start(args.start, **{k: float(v) for k, v in (s.split("=") for s in args.set)})
    relax = {} if args.old_limits else RELAX
    m = Shaper(config)
    z, c, info, price = m.solve(z, relax, seconds=args.seconds)
    report(z, c, info, price, relax)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": config, "design_vars": NAMES, "v": z[-1],
                       "points": [{"x": z[:-1].tolist()}]}, f)


if __name__ == "__main__":
    main()
