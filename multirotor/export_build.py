"""Export a build spec to the simulator/game config dirs (and optionally the
3D model + pr0p install).

    # from a spec file (e.g. one written by optimize_efficiency):
    uv run python -m multirotor.export_build \
        --spec quad_design_outputs/realized-build.json

    # or pick parts directly:
    uv run python -m multirotor.export_build \
        --key gf-65mm --name "Gemfan 65mm 1S micro" \
        --motor "GTS-V3 1203-11500" \
        --prop "Gemfan GF65MMS-2" --battery 680mAh

    # also regenerate the GLB and install into pr0p:
    uv run python -m multirotor.export_build --spec ... --glb --deploy

Writes quad + propeller (+ motor/battery when missing) configs into both the
SimITL repo checkout and pr0p's config dir, then prints the expected mass,
AUW TWR and hover throttle under both the optimizer model and SimITL-parity
physics so you know what the game should feel like before launching it.
"""

import argparse
import os
import subprocess
import sys

from . import build_spec as bs

GLB_GENERATOR = bs.ROOT / "model" / "generate_micro_glb.py"
INSTALL_SH = bs.ROOT / "pr0p-plugin" / "install.sh"


def _merge_spec(args):
    spec = {}
    if args.spec:
        spec.update(bs.load_spec(args.spec))
    for k in ("key", "name", "motor", "propeller", "battery"):
        v = getattr(args, k)
        if v is not None:
            spec[k] = v
    spec.setdefault("battery", "680mAh")
    missing = [k for k in ("key", "name", "motor", "propeller") if k not in spec]
    if missing:
        sys.exit(f"missing required spec fields: {missing} "
                 "(provide via --spec file or flags)")
    return spec


def _report(resolved, quad_json_path):
    """Performance expectations: optimizer-model numbers plus SimITL-parity
    hover from the just-written quad config."""
    from . import optimize_efficiency as oe
    from . import quad_model as qm
    from . import rate_plant as rp

    m = resolved["motor"]
    p = resolved["prop"]
    b = resolved["battery_name"]
    res = qm._evaluate_motor_with_prop(
        m, p["diameter_mm"] * 1e-3, p["blade_count"], p["pitch_mm"] * 1e-3,
        0.0, qm.VBAT, qm.OTHER_MASS_KG, qm.pa.CHORD_TO_DIAMETER_RATIO,
        qm.pa.CL_ALPHA, qm.pa.CD0, qm.pa.INDUCED_POWER_FACTOR,
        prop_mass_kg_override=p["mass_g"] * 1e-3,
        battery_mass_kg=oe.bm.mass_kg(b))
    hover = oe._result_hover_point(res, battery_name=b)
    unit = rp._unit(config_path=quad_json_path)
    sim_hover = rp.hover_point(unit)

    print(f"\n  {resolved['spec']['name']} ({resolved['spec']['key']})")
    print(f"    motor {m['name']}  +  prop {p['name']}  +  {b}")
    pos = resolved["positions_m"][0]
    print(f"    motor layout (+-{pos[0]*1e3:.1f}, +-{abs(pos[2])*1e3:.1f}) mm, "
          f"wheelbase {resolved['wheelbase_m']*1e3:.0f} mm")
    print(f"    AUW {resolved['auw_kg']*1e3:.1f} g   "
          f"TWR {float(res['twr']):.2f}   "
          f"{float(res['current_a']):.2f} A/motor   "
          f"spin-up {float(res['spin_up_s'])*1e3:.0f} ms")
    print(f"    hover throttle: optimizer model {hover['hover_throttle_frac']:.3f}   "
          f"SimITL-parity {sim_hover['frac']:.3f}   "
          f"(rc {2*sim_hover['frac']-1:+.3f})")
    print(f"    flight time est. {hover['flight_time_min']:.1f} min")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="export_build", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="build spec JSON (as written by optimize_efficiency)")
    ap.add_argument("--key", help="config/model key, e.g. hq-65mm-micro")
    ap.add_argument("--name", help="display name in the quad picker")
    ap.add_argument("--motor", help="catalogue motor name")
    ap.add_argument("--propeller", "--prop", dest="propeller",
                    help="catalogue propeller name")
    ap.add_argument("--battery", help="battery_model name (default 680mAh)")
    ap.add_argument("--glb", action="store_true",
                    help="regenerate the GLB model for this layout/prop")
    ap.add_argument("--motor-color",
                    help="motor bell color for the GLB (name or 'r,g,b'); "
                         "a spec file's motor_color field is used otherwise")
    ap.add_argument("--deploy", action="store_true",
                    help="run pr0p-plugin/install.sh (implies GLB is installed)")
    args = ap.parse_args(argv)

    spec = _merge_spec(args)
    resolved, written = bs.write_configs(spec)
    for d, paths in written.items():
        for p in paths:
            print(f"wrote {p}")

    quad_json = bs.SIMITL_CONFIG_DIR / "quad" / f"{spec['key']}.json"
    _report(resolved, quad_json)

    if args.glb:
        pos = resolved["positions_m"][0]
        out = bs.ROOT / "model" / f"{spec['key']}.glb"
        cmd = ["uv", "run", "--with", "trimesh", "--with", "UnityPy",
               "python", str(GLB_GENERATOR),
               "--motor-x", f"{pos[0]*1e3:.2f}",
               "--motor-z", f"{abs(pos[2])*1e3:.2f}",
               "--prop-diam", f"{resolved['prop']['diameter_mm']:.1f}",
               "--out", str(out)]
        color = args.motor_color or spec.get("motor_color")
        if color:
            cmd += ["--motor-color", color]
        print("\n$ " + " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=bs.ROOT)

    if args.deploy:
        env = dict(os.environ, KEY=spec["key"])
        print(f"\n$ KEY={spec['key']} {INSTALL_SH}")
        subprocess.run(["sh", str(INSTALL_SH)], check=True, env=env)

    print("\nDone. In-game: select "
          f"\"{spec['name']}\". Prereqs for --deploy: dotnet + pr0p at "
          "~/programs/pr0p. If you want this build in the controls model, "
          "point multirotor/rate_plant.py DEFAULT_QUAD_CONFIG at the new "
          "config.")


if __name__ == "__main__":
    main()
