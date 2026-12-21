"""Build spec -> game/simulator config files.

A build spec is a small JSON naming the real parts of a quad build:

    {"key": "hq-65mm-micro", "name": "HQ 65mm 1S Micro Freestyle",
     "motor": "GTS-V3 1203-11500",
     "propeller": "HQProp Ultralight 65mm 2-blade",
     "battery": "680mAh"}

Everything the sims need is derived here: prop aero params
(prop_factor_graph_model), prop inertia (prop_scaling), the squashed-X
motor layout, frame+electronics mass (frame_scaling), invInertia
(quad_inertia), and the quad/propeller/motor/battery config dicts.

optimize_efficiency writes specs for its realized pick and every Pareto
point under quad_design_outputs/; export_build.py turns a spec -- or
--motor/--prop/--battery flags -- into config files for both the SimITL
repo checkout and pr0p's ~/.config/unity3d/sigsegowl/pr0p/config.
"""

import json
import math
import re
from pathlib import Path

import numpy as np

from . import battery_model as bm
from . import frame_scaling as fs
from . import motor_scaling as ms
from . import prop_factor_graph_model as pa
from . import prop_scaling as ps
from . import quad_inertia as qi
from . import quad_model as qm

ROOT = Path(__file__).resolve().parents[1]
SIMITL_CONFIG_DIR = ROOT / "SimITL" / "tools" / "simitl-playback" / "config"
PR0P_CONFIG_DIR = (Path.home() / ".config" / "unity3d" / "sigsegowl"
                   / "pr0p" / "config")
OUTPUT_DIR = ROOT / "quad_design_outputs"

# --- Motor layout ------------------------------------------------------------
#
# Squashed-X around the 24mm x 90mm plate from frame_scaling.py: x is set by
# prop-tip-to-plate clearance (frame_scaling's arm_length_m() = prop radius +
# PROP_TIP_CLEARANCE_M, measured from the plate edge), z by prop-to-prop
# clearance (PROP_GAP_M between adjacent disks). This family only covers
# props that fit with motors inside the plate's z extent; bigger props need
# a longer plate or a different frame and are rejected loudly.
PLATE_HALF_WIDTH_M = 12.0e-3
PLATE_HALF_LENGTH_M = 45.0e-3
PROP_GAP_M = 5.0e-3
MOTOR_Y_M = 5.0e-3

# frameDragArea heuristic: the 51mm build used 0.0032 at its 102mm wheelbase
# and 0.0038 at 121mm -- frontal area scales roughly with wheelbase.
DRAG_AREA_PER_WHEELBASE = 0.0032 / 102.0e-3


def motor_layout_m(prop_diameter_m):
    """Four motor mount positions [(x,y,z), ...] in the motor1..4 order used
    by the quad config: (+x,-z), (+x,+z), (-x,-z), (-x,+z)."""
    r = 0.5 * prop_diameter_m
    x = PLATE_HALF_WIDTH_M + r + fs.PROP_TIP_CLEARANCE_M
    z = r + 0.5 * PROP_GAP_M
    if z > PLATE_HALF_LENGTH_M:
        raise ValueError(
            f"prop diameter {prop_diameter_m*1e3:.0f}mm needs z separation "
            f"{2*z*1e3:.0f}mm > plate length {2*PLATE_HALF_LENGTH_M*1e3:.0f}mm "
            "-- this layout family does not stretch the plate; extend the "
            "frame model first")
    return [(x, MOTOR_Y_M, -z), (x, MOTOR_Y_M, z),
            (-x, MOTOR_Y_M, -z), (-x, MOTOR_Y_M, z)]


def _slug(name):
    """filename slug matching the existing convention: 'HQProp Ultralight
    65mm 2-blade' -> 'hqprop-ultralight-65mmx2'."""
    s = re.sub(r"\s*(\d+)\s*-?\s*blade", r"x\1", name.lower())
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", s)).strip("-")


def _find_row(rows, name):
    for r in rows:
        if r["name"] == name:
            return r
    names = "\n  ".join(r["name"] for r in rows)
    raise KeyError(f"no catalogue row named {name!r}; choices:\n  {names}")


def motor_row(name):
    """Catalogue motor row by name, normalized to the float-typed shape
    nearest_catalogue_motor/_evaluate_motor_with_prop expect."""
    row = _find_row(ms._MOTOR_ROWS, name)
    return {
        "name": row["name"], "vendor": row["vendor"],
        "kv_rpm_per_v": float(row["kv_rpm_per_v"]),
        "resistance_ohm": float(row["resistance_ohm"]) if row["resistance_ohm"] else None,
        "mass_g": float(row["mass_g"]),
        "i0_a": float(row["i0_a"]) if row["i0_a"] else None,
        "stator_diameter_mm": float(row["stator_diameter_mm"]),
        "stator_height_mm": float(row["stator_height_mm"]),
        "max_current_a": float(row["max_current_a"]) if row["max_current_a"] else None,
        "cells": row["cells"],
    }


def prop_row(name):
    """Catalogue prop row by name, float-typed like nearest_catalogue_prop's
    return value."""
    row = _find_row(ps._PROP_ROWS, name)
    if not row["pitch_mm"]:
        raise KeyError(f"catalogue prop {name!r} has no pitch -- can't model it")
    return {
        "name": row["name"], "vendor": row["vendor"],
        "diameter_mm": float(row["diameter_mm"]),
        "pitch_mm": float(row["pitch_mm"]),
        "blade_count": float(row["blade_count"]),
        "mass_g": float(row["mass_g"]),
        "hub_bore_mm": float(row["hub_bore_mm"]) if row["hub_bore_mm"] else None,
    }


def _existing_config_name(config_dir, kind, slug):
    """If <config_dir>/<kind>/<slug>.json exists, return its 'name' field
    verbatim (the quad config references components by name)."""
    p = Path(config_dir) / kind / f"{slug}.json"
    if p.is_file():
        return json.loads(p.read_text())["name"]
    return None


def prop_config_dict(prow):
    """propeller/*.json body for a catalogue prop row. Aero params come from
    the factor-graph reduced-order model; inertia uses the REAL datasheet
    mass (not the prop_mass_kg fit)."""
    d_m = prow["diameter_mm"] * 1e-3
    pitch_m = prow["pitch_mm"] * 1e-3
    aero = pa.to_simitl_params(d_m, pitch_m, prow["blade_count"])
    return {
        "version": 2,
        "name": prow["name"],
        "fileName": _slug(prow["name"]),
        "buildIn": False,
        "description": (
            f"{prow['diameter_mm']:.0f}mm {prow['blade_count']:.0f}-blade prop "
            f"({prow['pitch_mm']:.1f}mm pitch, P/D "
            f"{prow['pitch_mm']/prow['diameter_mm']:.2f}). Thrust/torque "
            "factors from the wing_optimization factor-graph reduced-order "
            "model."),
        "bladeCount": int(prow["blade_count"]),
        "propMaxRpm": float(aero["prop_max_rpm"]),
        "propAudioPitch": 1.1,
        "propAFactor": float(aero["prop_a_factor"]),
        "propTorqueFactor": float(aero["prop_torque_factor"]),
        "propInertia": float(ps.prop_inertia_kg_m2(
            prow["mass_g"] * 1e-3, prow["diameter_mm"])),
        "propThrustFactor": {
            "x": float(aero["thrust_factor_x"]),
            "y": float(aero["thrust_factor_y"]),
            "z": float(aero["thrust_factor_z"]),
        },
        # gyro-noise harmonic amps: stock props run 0.1/0.3; the sprop r30
        # stock config uses 0.02/0.04 -- right level for a quiet micro.
        "propHarmonic1Amp": 0.02,
        "propHarmonic2Amp": 0.04,
        "mass": round(prow["mass_g"] * 1e-3, 8),
        "durability": 1.0,
    }


def motor_config_dict(mrow):
    """motor/*.json body for a catalogue motor row. Only emitted when the
    target config dir doesn't already carry this motor -- existing configs
    may be hand-tuned (imbalance, thermal constants) and are never
    overwritten."""
    kv = mrow["kv_rpm_per_v"]
    model = re.sub(r"-(\d+)$", r" \1", mrow["name"])
    i0 = mrow["i0_a"] if mrow["i0_a"] is not None else qm.no_load_current_a(kv)
    return {
        "version": 3,
        "name": f"{mrow['vendor']} {model}kV",
        "fileName": _slug(mrow["name"]),
        "buildIn": False,
        "description": (
            f"{kv:.0f}kV motor. R={mrow['resistance_ohm']:.3f} ohm, "
            f"I0={i0:.3f} A from the wing_optimization motor catalogue."),
        "motorKV": float(kv),
        "motorR": float(mrow["resistance_ohm"]),
        "motorI0": float(i0),
        "motorRth": 35.0,
        "motorCth": 2.5,
        "motorMaxT": 128.0,
        "motorImbalance": {"x": 2.0, "y": 1.0, "z": 0.8},
        "mass": round(mrow["mass_g"] * 1e-3, 8),
    }


def battery_config_dict(battery_name):
    """battery/*.json body for a battery_model name (the LAVA II 1S family)."""
    cap = bm.capacity_mah(battery_name)
    return {
        "version": 3,
        "name": f"LAVA II 1s {cap:.0f}mah",
        "fileName": f"lava-1s-{cap:.0f}mah",
        "buildIn": False,
        "description": (
            f"BetaFPV LAVA II 1S HV-LiPo {cap:.0f}mAh, "
            f"{bm.mass_kg(battery_name)*1e3:.1f}g, "
            f"~{bm.r_int_ohm(battery_name)*1e3:.1f} mOhm internal resistance."),
        "maxVoltageSag": 0.3,
        "batCellCount": 1,
        "batCapacityCharged": cap,
        "batCapacity": cap,
        "mass": bm.mass_kg(battery_name),
    }


def resolve(spec):
    """All derived numbers for a spec dict, in one place."""
    mrow = motor_row(spec["motor"])
    prow = prop_row(spec["propeller"])
    bname = spec.get("battery", "680mAh")
    bm.capacity_mah(bname)  # raises early on a bad name

    d_m = prow["diameter_mm"] * 1e-3
    positions = motor_layout_m(d_m)
    frame_mass = float(fs.frame_mass_kg(d_m))
    frame_electronics_mass = frame_mass + qm.OTHER_MASS_KG
    auw_kg = (frame_electronics_mass + bm.mass_kg(bname)
              + 4.0 * (mrow["mass_g"] + prow["mass_g"]) * 1e-3)
    inertia = qi.quad_inertia(
        motor_positions=np.array(positions),
        motor_mass=mrow["mass_g"] * 1e-3,
        prop_mass=prow["mass_g"] * 1e-3,
        battery_mass=bm.mass_kg(bname),
        frame_electronics_mass=frame_electronics_mass)
    wheelbase_m = 2.0 * math.hypot(positions[0][0], positions[0][2])
    return dict(
        spec=spec, motor=mrow, prop=prow, battery_name=bname,
        positions_m=positions, frame_mass_kg=frame_mass,
        frame_electronics_mass_kg=frame_electronics_mass,
        auw_kg=auw_kg, inv_inertia=1.0 / inertia["I"],
        wheelbase_m=wheelbase_m,
        drag_area=round(DRAG_AREA_PER_WHEELBASE * wheelbase_m, 4),
    )


def quad_config_dict(resolved):
    """quad/*.json body for a resolved spec."""
    spec = resolved["spec"]
    positions = resolved["positions_m"]
    inv = resolved["inv_inertia"]
    return {
        "version": 4,
        "name": spec["name"],
        "fileName": spec["key"],
        "buildIn": False,
        "description": spec.get("description", (
            f"{resolved['prop']['diameter_mm']:.0f}mm build: "
            f"{resolved['motor']['name']} + {resolved['prop']['name']} on "
            f"{resolved['battery_name']}. Generated by "
            "multirotor/build_spec.py.")),
        "frameDragArea": {
            "x": resolved["drag_area"],
            "y": 0.003,
            "z": resolved["drag_area"],
        },
        "frameDragConstant": 1.2,
        "mass": round(resolved["frame_electronics_mass_kg"], 4),
        "invInertia": {
            "x": round(float(inv[0]), 1),
            "y": round(float(inv[1]), 1),
            "z": round(float(inv[2]), 1),
        },
        # Noise/disturbance params: stock 5" values shake an ~80g micro badly.
        # Playback-harness measured: propWashFactor 1.0 -> mot_std ~140 in a
        # descent (violent ~20-35Hz wobble), 0.0 -> ~10; all-noise-zero -> ~2.
        # Quiet-micro values below keep a whisper of texture, not the shake.
        "gyroBaseNoiseAmp": spec.get("gyro_noise_amp", 0.003),
        "gyrobaseNoiseFreq": 333.0,
        "frameHarmonic1Amp": 0.0,
        "frameHarmonic1Freq": 300.0,
        "frameHarmonic2Amp": 0.0,
        "frameHarmonic2Freq": 600.0,
        "minPropWashSpeed": 1.0,
        "maxPropWashSpeed": 8.0,
        "propWashAngleOfAttack": 0.15,
        "propWashFactor": spec.get("propwash_factor", 0.1),
        "maxGroundEffectDist": 0.08,
        **{f"motor{i}Pos": {"x": positions[i-1][0], "y": positions[i-1][1],
                            "z": positions[i-1][2]} for i in (1, 2, 3, 4)},
        "motor1Dir": -1.0, "motor2Dir": 1.0,
        "motor3Dir": 1.0, "motor4Dir": -1.0,
        "motorVariance": {"x": 0.995, "y": 0.99, "z": 0.99, "w": 1.005},
        "motor": spec.get("motor_config_name",
                         motor_config_dict(resolved["motor"])["name"]),
        "propeller": resolved["prop"]["name"],
        "battery": spec.get("battery_config_name",
                            battery_config_dict(resolved["battery_name"])["name"]),
        "vtx": "25mW analog vtx",
        "soundMaxRpm": 40000.0,
        "model": spec["key"],
    }


def write_configs(spec, config_dirs=(SIMITL_CONFIG_DIR, PR0P_CONFIG_DIR)):
    """Write quad + propeller (+ motor/battery if absent) configs into each
    config dir. Returns {dir: [paths]}. Existing motor/battery configs are
    kept -- only their names are referenced, never overwritten."""
    resolved = resolve(spec)
    written = {}
    for d in config_dirs:
        paths = []
        prop_cfg = prop_config_dict(resolved["prop"])
        quad_cfg = quad_config_dict(resolved)
        bat_cfg = battery_config_dict(resolved["battery_name"])

        # reuse existing component config names if already present
        existing_motor = _existing_config_name(
            d, "motor", _slug(resolved["motor"]["name"]))
        if existing_motor:
            quad_cfg["motor"] = existing_motor
        else:
            motor_cfg = motor_config_dict(resolved["motor"])
            p = Path(d) / "motor" / f"{motor_cfg['fileName']}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(motor_cfg, indent=4) + "\n")
            paths.append(p)
            quad_cfg["motor"] = motor_cfg["name"]

        if _existing_config_name(d, "battery", bat_cfg["fileName"]):
            quad_cfg["battery"] = _existing_config_name(
                d, "battery", bat_cfg["fileName"])
        else:
            p = Path(d) / "battery" / f"{bat_cfg['fileName']}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(bat_cfg, indent=4) + "\n")
            paths.append(p)
            quad_cfg["battery"] = bat_cfg["name"]

        for kind, cfg in (("propeller", prop_cfg), ("quad", quad_cfg)):
            p = Path(d) / kind / f"{cfg['fileName']}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cfg, indent=4) + "\n")
            paths.append(p)
        written[str(d)] = paths
    return resolved, written


def spec_from_realized(best, battery_name="680mAh", key=None, name=None):
    """Build-spec dict from a realized_design/_catalogue_combos result."""
    motor = best["motor"]["name"] if isinstance(best["motor"], dict) else best["motor"]
    prop = best["prop"]["name"] if isinstance(best["prop"], dict) else best["prop"]
    diam = prop_row(prop)["diameter_mm"]
    return {
        "key": key or f"opt-{diam:.0f}mm",
        "name": name or f"Optimized {diam:.0f}mm 1S micro",
        "motor": motor,
        "propeller": prop,
        "battery": battery_name,
    }


def load_spec(path):
    return json.loads(Path(path).read_text())


def save_spec(spec, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(spec, indent=4) + "\n")
    return path
