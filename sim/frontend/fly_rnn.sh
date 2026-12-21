#!/usr/bin/env bash
# wingsim on the joint RNN firmware (acro + waypoints): the config and the lap
# from sim/rl/puffer/wingsim_rnn.py.  Extra arguments go to wingsim, e.g.
#   sim/frontend/fly_rnn.sh --no-gps        # the GPS never fixes (RNN ACRO only)
#   sim/frontend/fly_rnn.sh --preset 1      # hand launch instead of the hover
# Switches: ch5 high ARM; ch6 high RNN waypoints, mid RNN ACRO; ch7 low hover
# angle, mid acro, high forward angle; ch8 high INDI.
here="$(cd "$(dirname "$0")" && pwd)"
exec "$here/build/wingsim" --wing pod_abs_trim --eeprom "$here/rnn/joint.bin" \
  --course "$here/rnn/lap_course.json" --rnn --preset 2 "$@"
