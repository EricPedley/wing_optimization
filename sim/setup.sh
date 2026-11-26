#!/usr/bin/env bash
# One-step setup for the tailsitter flight sim (wingsim).
#
#   sim/setup.sh
#
# Checks the tools it needs, fetches the SimITL/Betaflight submodules,
# builds SimITL, generates the scenery and builds wingsim.  Safe to rerun:
# each step is skipped or redone incrementally.  It never discards changes:
# if your SimITL checkout has local work on another commit it stops and
# says what to do.
#
# Options (environment variables):
#   SIMITL_ROOT=<dir>   build against a SimITL checkout other than the
#                       repo's SimITL/ submodule (e.g. a git worktree)
#   JOBS=<n>            parallel build jobs (default: all cores)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIMITL_ROOT="${SIMITL_ROOT:-$REPO/SimITL}"
SIMITL_ROOT="$(cd "$SIMITL_ROOT" 2>/dev/null && pwd || echo "$SIMITL_ROOT")"
JOBS="${JOBS:-$(nproc)}"
LOGDIR="$REPO/sim/frontend/build/setup-logs"

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
ok()   { printf '    ok: %s\n' "$*"; }
die()  { printf '\n\033[31mERROR:\033[0m %b\n' "$*" >&2; exit 1; }

# run a long command quietly; on failure show the end of its log
run_logged() {
  local name="$1"; shift
  mkdir -p "$LOGDIR"
  local log="$LOGDIR/$name.log"
  if ! "$@" >"$log" 2>&1; then
    tail -n 40 "$log" >&2
    die "$name failed (full log: $log)"
  fi
}

# GitHub over HTTPS: the submodule URLs are SSH (git@github.com:...), which
# needs a GitHub SSH key; every repo involved is public, so HTTPS needs none.
git_https() { git -c url."https://github.com/".insteadOf="git@github.com:" "$@"; }

# ---------------------------------------------------------------- 1. tools
step "Checking required tools"
missing_apt=()
command -v git      >/dev/null || missing_apt+=(git)
command -v cmake    >/dev/null || missing_apt+=(cmake)
command -v g++      >/dev/null || missing_apt+=(build-essential)
command -v make     >/dev/null || missing_apt+=(build-essential)
command -v pkg-config >/dev/null || missing_apt+=(pkg-config)
command -v curl     >/dev/null || missing_apt+=(curl)
if command -v pkg-config >/dev/null && ! pkg-config --exists sdl2; then
  missing_apt+=(libsdl2-dev)
fi
if ((${#missing_apt[@]})); then
  die "missing system packages. Install them with:\n\n    sudo apt install $(printf '%s\n' "${missing_apt[@]}" | sort -u | tr '\n' ' ')\n\nthen rerun sim/setup.sh"
fi
if ! command -v uv >/dev/null; then
  die "uv (the Python runner) is not installed. Install it with:\n\n    curl -LsSf https://astral.sh/uv/install.sh | sh\n\nthen open a new terminal and rerun sim/setup.sh"
fi
cmake_ver="$(cmake --version | head -1 | awk '{print $3}')"
if [ "$(printf '%s\n3.16\n' "$cmake_ver" | sort -V | head -1)" != "3.16" ]; then
  die "cmake $cmake_ver is too old (need 3.16+)"
fi
ok "git, cmake $cmake_ver, g++, SDL2, uv"

# ------------------------------------------------------- 2. SimITL sources
step "Fetching SimITL and Betaflight sources"
if [ "$SIMITL_ROOT" = "$REPO/SimITL" ]; then
  pinned="$(git -C "$REPO" ls-tree HEAD SimITL | awk '{print $3}')"
  if [ ! -e "$SIMITL_ROOT/.git" ]; then
    run_logged submodules git_https -C "$REPO" submodule update --init --recursive SimITL
  else
    current="$(git -C "$SIMITL_ROOT" rev-parse HEAD)"
    if [ "$current" != "$pinned" ]; then
      if [ -n "$(git -C "$SIMITL_ROOT" status --porcelain)" ]; then
        die "SimITL/ is on commit ${current:0:7} with uncommitted changes, but this
repo needs ${pinned:0:7}. Not touching it. Either commit or stash that work, or
build from a separate checkout instead:

    git -C $REPO/SimITL worktree add --detach $(dirname "$REPO")/SimITL-sim $pinned
    SIMITL_ROOT=$(dirname "$REPO")/SimITL-sim $REPO/sim/setup.sh"
      fi
      die "SimITL/ is on commit ${current:0:7}$(git -C "$SIMITL_ROOT" symbolic-ref -q --short HEAD | sed 's/^/ (branch /;s/$/)/'),
but this repo needs ${pinned:0:7}. It has no uncommitted changes, so you can switch it with:

    git submodule update --init --recursive SimITL

(your branch keeps its commits), then rerun sim/setup.sh. Or set
SIMITL_ROOT to another checkout at ${pinned:0:7}."
    fi
    # at the pinned commit: make sure the nested submodules are there too
    if git -C "$SIMITL_ROOT" submodule status --recursive | grep -q '^+'; then
      git -C "$SIMITL_ROOT" submodule status --recursive | grep '^+' >&2
      die "a submodule inside SimITL/ is not at the commit SimITL expects (above).
If you did not mean to change it: git -C SimITL submodule update --recursive"
    fi
    run_logged submodules git_https -C "$SIMITL_ROOT" submodule update --init --recursive
  fi
else
  [ -d "$SIMITL_ROOT/src" ] || die "SIMITL_ROOT=$SIMITL_ROOT is not a SimITL checkout"
  pinned="$(git -C "$REPO" ls-tree HEAD SimITL | awk '{print $3}')"
  current="$(git -C "$SIMITL_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [ "$current" != "$pinned" ]; then
    printf '    warning: %s is at %s; this repo pins SimITL %s\n' \
      "$SIMITL_ROOT" "${current:0:7}" "${pinned:0:7}"
  fi
  run_logged submodules git_https -C "$SIMITL_ROOT" submodule update --init --recursive
fi
ok "$SIMITL_ROOT"

# ----------------------------------------------------------- 3. build SimITL
step "Building SimITL (Betaflight SITL + physics); the first build takes a few minutes"
run_logged simitl-configure cmake -S "$SIMITL_ROOT" -B "$SIMITL_ROOT/build/linux" -DCMAKE_BUILD_TYPE=Release
run_logged simitl-build cmake --build "$SIMITL_ROOT/build/linux" -j "$JOBS"
ok "$SIMITL_ROOT/build/linux/src/libSimITL.so"

# ------------------------------------------------------------- 4. scenery
step "Generating scenery (houses, power lines)"
scenery="$REPO/sim/assets/terrain/scenery.bin"
if [ -f "$scenery" ]; then
  ok "already there"
else
  # only numpy is needed, not the project's optimizer stack
  (cd "$REPO" && run_logged scenery uv run --no-project --with numpy --with pillow \
     python -m sim.scenery)
  ok "$scenery"
fi

# ------------------------------------------------------------ 5. wingsim
step "Building wingsim (downloads raylib 5.5 on the first run)"
run_logged wingsim-configure cmake -S "$REPO/sim/frontend" -B "$REPO/sim/frontend/build" \
  -DCMAKE_BUILD_TYPE=Release -DSIMITL_ROOT="$SIMITL_ROOT"
run_logged wingsim-build cmake --build "$REPO/sim/frontend/build" -j "$JOBS"
run_logged wingmesh-test "$REPO/sim/frontend/build/test_wingmesh" "$REPO/sim/as_built.json"
ok "$REPO/sim/frontend/build/wingsim"

cat <<EOF

$(printf '\033[1;32m')Done.$(printf '\033[0m') Fly the pod_abs wing (hover start):

    $REPO/sim/frontend/build/wingsim --wing pod_abs --preset 2

Keyboard (no radio plugged in): arrows = roll/pitch, W/S = throttle,
A/D = yaw, space = arm switch. Keep throttle at zero, then press space to arm.
H shows the help overlay. Other wings: --wing <name> from sim/wings/.
EOF
