#!/bin/bash
# Build the abplus-gym installation ($ABP_HOME, default ~/isaac-abplus) from your own copy of the game.
#
#   sdk/engine/setup_runtime.sh [--game-dir DIR] [--home DIR]
#
#  1. copies the game directory (default: the Steam library's "The Binding of Isaac Rebirth", where
#     Afterbirth+ is installed) to $ABP_HOME/runtime unless that exists; the Steam directory is only read;
#  2. checks that runtime/isaac.x64 is the supported build: abp_turbo patches fixed addresses of
#     Afterbirth+ v1.06.T1 for Linux (Steam build 22878971);
#  3. appends the ABP_LUA hook to runtime/resources/scripts/main.lua (the original is kept as main.lua.orig),
#     so that a game started with --luadebug and ABP_LUA=<file> runs that file (the bridge mod);
#  4. builds libabp_turbo.so and installs it, the GL lists and run_instance.sh into $ABP_HOME/tools.
# Running it again is safe: an existing runtime is kept and the hook is added once.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ABP_HOME=${ABP_HOME:-$HOME/isaac-abplus}
GAME_DIR=
for candidate in "$HOME/.local/share/Steam/steamapps/common/The Binding of Isaac Rebirth" \
                 "$HOME/.steam/steam/steamapps/common/The Binding of Isaac Rebirth"; do
  if [ -z "$GAME_DIR" ] && [ -f "$candidate/isaac.x64" ]; then GAME_DIR=$candidate; fi
done
while [ $# -gt 0 ]; do
  case "$1" in
    --game-dir) GAME_DIR=$2; shift 2 ;;
    --home) ABP_HOME=$2; shift 2 ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
EXPECTED=4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15
RUNTIME=$ABP_HOME/runtime
mkdir -p "$ABP_HOME/tools" "$ABP_HOME/instances"
if [ ! -d "$RUNTIME" ]; then
  if [ -z "$GAME_DIR" ] || [ ! -f "$GAME_DIR/isaac.x64" ]; then
    echo "no isaac.x64 found; pass --game-dir <the game's install directory>" >&2
    exit 1
  fi
  echo "copying $GAME_DIR -> $RUNTIME"
  cp -a "$GAME_DIR" "$RUNTIME"
fi
actual=$(sha256sum "$RUNTIME/isaac.x64" | cut -d' ' -f1)
if [ "$actual" != "$EXPECTED" ]; then
  echo "$RUNTIME/isaac.x64 is not the supported build (sha256 $actual, expected $EXPECTED)." >&2
  echo "abp_turbo works only with Afterbirth+ v1.06.T1 for Linux (Steam build 22878971)." >&2
  exit 1
fi
MAIN=$RUNTIME/resources/scripts/main.lua
if ! grep -q 'os.getenv("ABP_LUA")' "$MAIN"; then
  [ -f "$MAIN.orig" ] || cp -p "$MAIN" "$MAIN.orig"
  [ -z "$(tail -c 1 "$MAIN")" ] || echo >> "$MAIN"   # the shipped file has no final newline
  cat >> "$MAIN" <<'EOF'
-- abplus-gym: with --luadebug and ABP_LUA set, load an external control script.
if os ~= nil and os.getenv ~= nil then
  local abp = os.getenv("ABP_LUA")
  if abp ~= nil and abp ~= "" then
    local ok, err = pcall(dofile, abp)
    if not ok then Isaac.DebugString("ABP_LUA error: " .. tostring(err)) end
  end
end
EOF
  echo "added the ABP_LUA hook to $MAIN"
fi
gcc -shared -fPIC -O2 -Wall -o "$ABP_HOME/tools/libabp_turbo.so" "$HERE/abp_turbo.c" -ldl
install -m 0644 "$HERE/null_render_e.txt" "$HERE/stub_render_f.txt" "$HERE/stub_render_g.txt" "$HERE/stub_render_h.txt" "$ABP_HOME/tools/"
install -m 0755 "$HERE/run_instance.sh" "$ABP_HOME/tools/"
echo "ready: ABP_HOME=$ABP_HOME (export it if it is not the default)"
