"""A tailsitter.dat with a coarser (or finer) aero lattice: the strip, panel and lattice records
rebuilt from the wing config at another spanwise strip count and chordwise split, everything else
(plant, reference, courses, force model) copied from the source file.  For a fast research env:
the lattice cost scales with strips x chordwise panels (the dense solve with its square).

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.coarse_dat SRC.dat OUT.dat --strips 15 --front 2 --aft 1

--strips: the main wing's strips (the config's num_strips, odd); --winglet: each winglet's.
--check: rebuild at the source's own resolution and compare with the source's records.
"""

import argparse

import numpy as np

from sim import wing_config
from sim import wing_jax as wj
from sim.mpc import fig8 as F
from sim.rl.puffer.export import strip_constants, write
from sim.rl.puffer.sitl_flight import records


def feature_edges(w, dy_max, merge=0.004):
    """The right half's strip edges |y|: the centre strip's (the root block), the panel break,
    the elevon's ends, the prop wash's edges and the motor line, the tip -- features closer than
    `merge` m taken as one -- with each gap split evenly into strips no wider than dy_max."""
    semi, r = 0.5 * float(w["span"]), float(w["root_half_width"])
    hw = 0.5 * float(w["slipstream_width"]) * float(w["prop_diameter"])
    my = float(w["motor_y"])
    f = sorted(x for x in (r + float(w["break_t"]) * (semi - r), float(w["elevon_in"]), float(w["elevon_out"]),
                           my - hw, my, my + hw) if r < x < semi)
    pts = [r]
    for x in f:
        if x - pts[-1] >= merge and semi - x >= merge:
            pts.append(x)
    pts.append(semi)
    e = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.ceil((b - a) / dy_max - 1e-9)))
        e += list(a + (b - a) * np.arange(1, k + 1) / k)
    return np.array(e)


def rebuild(strips_n=None, front=None, aft=None, winglet=None, dy_max=None):
    if front is not None:
        wj.N_FRONT, wj.N_AFT = front, aft
        wj.N_CHORD = front + aft
    p = wing_config.load(F.WING)
    if strips_n is not None:
        p.num_strips = strips_n
    if winglet is not None and p.winglet is not None:
        p.winglet["n"] = winglet
    w = wj.wing_from_params(p)
    s = wj.strips(w, p.num_strips, edges=None if dy_max is None else feature_edges(w, dy_max))
    return strip_constants(w, s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--strips", type=int)
    ap.add_argument("--front", type=int, default=wj.N_FRONT)
    ap.add_argument("--aft", type=int, default=wj.N_AFT)
    ap.add_argument("--winglet", type=int, help="strips per winglet (the config's numStrips)")
    ap.add_argument("--dy", type=float, help="feature-aligned main-wing strips no wider than this (m), "
                    "edges on the elevon's ends and the prop wash's (instead of --strips)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    src = records(a.src)
    if a.check:
        n, strip, panel, mats = rebuild()
        bad = 0
        for pre, d in (("s_", strip), ("p_", panel), ("m_", mats)):
            for k, v in d.items():
                ref = src.get(pre + k)
                v = np.asarray(v, float).reshape(-1)
                if ref is None or ref.shape != v.shape or not np.allclose(ref, v, rtol=1e-6, atol=1e-9):
                    bad += 1
                    print(f"  differs: {pre + k} {None if ref is None else ref.shape} vs {v.shape}")
        print(f"rebuild at the source's resolution ({n} strips): {bad} records differ")
        return
    n, strip, panel, mats = rebuild(a.strips, a.front, a.aft, a.winglet, a.dy)
    recs = {k: v for k, v in src.items() if not k.startswith(("s_", "p_", "m_"))}
    recs["n_strip"], recs["n_chord"] = n, a.front + a.aft
    recs.update({"s_" + k: v for k, v in strip.items()})
    recs.update({"p_" + k: v for k, v in panel.items()})
    recs.update({"m_" + k: v for k, v in mats.items()})
    print(f"{n} strips x {a.front + a.aft} chordwise = {n * (a.front + a.aft)} panels")
    write(a.out, recs)


if __name__ == "__main__":
    main()
