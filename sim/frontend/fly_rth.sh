#!/usr/bin/env bash
# wingsim on the firmware image that is about to be flashed: RNN return to home on ch8, laps from anywhere.
#   sim/frontend/fly_rth.sh                 # Cherry Chase, its latest QGroundControl mission
#   sim/frontend/fly_rth.sh --rth 30        # hovers 30 m above home (the FC's rnn_rth_alt; 5-100, 20 if not given)
#   sim/frontend/fly_rth.sh --site ""       # the default map, with the training lap
#   sim/frontend/fly_rth.sh --plan x.plan   # this mission, not the latest
# Other arguments go to wingsim.  Switches, as on the plane: ch5 high ARM; ch6 high RNN waypoints, mid RNN ACRO,
# low your own mode; ch7 low hover angle, mid acro, high forward angle; ch8 high RETURN HOME, over ch6.
# The airframe has the real plane's thrust and control response (12-25 log), as the policy's tests do.
# WINGSIM_FW: the firmware's SITL, its simitl-wing under build/linux/tools and libSimITL.so under build/linux/src.
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; repo="$(cd "$here/../.." && pwd)"
export SIMITL_ROOT="${WINGSIM_FW:-$HOME/.local/share/wingsim/zl1}"
lib="$SIMITL_ROOT/build/linux/src"
[ -f "$lib/libSimITL.so" ] || { echo "no firmware simulator in $SIMITL_ROOT (set WINGSIM_FW)" >&2; exit 1; }
export SIM_FLIGHT="${SIM_FLIGHT-0.020,0.008,1.9,0.67,-0.0000025,0.00009,0.00003,-0.00001}"
site=cherry_chase plan= rth=20 args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --site) site="${2-}"; shift ;;
    --plan) plan="$(realpath -- "${2-}")" || exit 2; shift ;;
    --rth) rth="${2-}"; shift ;;
    *) args+=("$1") ;;
  esac
  [ $# -gt 0 ] && shift
done
case "$rth" in ''|*[!0-9]*) echo "--rth: whole metres, 5 to 100" >&2; exit 2 ;; esac
[ "$rth" -ge 5 ] && [ "$rth" -le 100 ] || { echo "--rth: 5 to 100 m" >&2; exit 2; }
cache="$HOME/.cache/wingsim/rth/$(basename "$SIMITL_ROOT")_$rth"
cd "$repo" || exit 1
# the config, booted and read back on this firmware; made again when the firmware or its writer changes
if [ ! -f "$cache/joint.bin" ] || [ "$lib/libSimITL.so" -nt "$cache/joint.bin" ] || [ sim/rl/puffer/wingsim_rnn.py -nt "$cache/joint.bin" ]; then
  mkdir -p "$cache"
  JAX_PLATFORMS=cpu PYTHONPATH="$repo" uv run --with websocket-client python -m sim.rl.puffer.wingsim_rnn --rth "$rth" --out "$cache" \
    || { rm -f "$cache/joint.bin"; exit 1; }
fi
eep="$cache/joint.bin" course="$cache/lap_course.json"
if [ -n "$site" ]; then
  uv run --with websocket-client python -m sim.qgc_mission --site "$site" ${plan:+--plan "$plan"} \
    --joint "$cache/joint.bin" --engage-radius 500 --out "$cache/mission" || exit 1
  eep="$cache/mission/mission.bin" course="$cache/mission/mission_course.json"
fi
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/build/wingsim" --wing "$here/rnn/pod_abs_trim_flight.json" --site "$site" \
  --eeprom "$eep" --course "$course" --rnn --rth "$rth" --preset 2 "${args[@]}"
