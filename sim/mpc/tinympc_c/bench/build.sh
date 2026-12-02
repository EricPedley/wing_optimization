#!/bin/bash
# Build the TinyMPC timing firmware for the spare BETAFPVG473 FC.
#   sim/mpc/tinympc_c/bench/build.sh WORKDIR
# Exports the controller (export.py, with closed-loop test vectors), takes a
# clean copy of SimITL's Betaflight (git archive, the repo is not touched),
# adds the solver and the `mpcbench` CLI command, and builds
# WORKDIR/bf/obj/*.hex.  Flash with sim/fc/dfuse_flash.py, then run `mpcbench`.
set -euo pipefail
W=${1:?workdir}
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
HERE=$ROOT/sim/mpc/tinympc_c
BF=$ROOT/SimITL/extern/betaflight
ARM_SDK_DIR=${ARM_SDK_DIR:-$HOME/code/betaflight/tools/arm-gnu-toolchain-13.3.rel1-x86_64-arm-none-eabi}
mkdir -p "$W"
(cd "$ROOT" && PYTHONPATH=. uv run --with tinympc python -m sim.mpc.tinympc_c.export "$W/cdata" | grep -v "converged in")
gcc -O2 -Wall -I "$HERE" -I "$W/cdata" "$HERE/tiny.c" "$W/cdata/tiny_data.c" "$HERE/host_test.c" -lm -o "$W/cdata/host_test"
"$W/cdata/host_test"
rm -rf "$W/bf" && mkdir -p "$W/bf"
git -C "$BF" archive HEAD | tar -x -C "$W/bf"
rm -rf "$W/bf/src/config" && cp -r "$BF/src/config" "$W/bf/src/config" && rm -rf "$W/bf/src/config/.git"
mkdir -p "$W/bf/src/main/mpc"
cp "$HERE"/tiny.[ch] "$W"/cdata/tiny_data.[ch] "$W/cdata/tiny_vectors.h" "$HERE"/bench/mpc_bench.[ch] "$W/bf/src/main/mpc/"
python3 "$HERE/bench/patch_betaflight.py" "$W/bf"
make -C "$W/bf" CONFIG=BETAFPVG473 ARM_SDK_DIR="$ARM_SDK_DIR" -j16 hex 2>&1 | grep -E " error|Error" || true
ls "$W"/bf/obj/*.hex
