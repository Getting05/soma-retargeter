#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
runtime="$PWD/.remote-ui"
umask 077
mkdir -p "$runtime/logs"
exec 9>"$runtime/server.lock"
flock -n 9
pids=()
cleanup(){ for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
trap 'exit 0' INT TERM
for x in Xvfb xauth xdpyinfo x11vnc openbox websockify; do command -v "$x" >/dev/null; done
export DISPLAY="${SOMA_DISPLAY:-:94}" XAUTHORITY="$runtime/Xauthority"
vnc_port="${SOMA_VNC_PORT:-15900}"
web_port="${SOMA_WEB_PORT:-16080}"
novnc="${SOMA_NOVNC_ROOT:-/usr/share/novnc}"
test -f "$novnc/vnc.html"
touch "$XAUTHORITY"
xauth -f "$XAUTHORITY" add "$DISPLAY" MIT-MAGIC-COOKIE-1 "$(python3 -c 'import secrets;print(secrets.token_hex(16))')"
Xvfb "$DISPLAY" -screen 0 1600x1000x24 -nolisten tcp -auth "$XAUTHORITY" >"$runtime/logs/xvfb.log" 2>&1 &
pids+=("$!")
for i in $(seq 1 30); do xdpyinfo >/dev/null 2>&1 && break; sleep 1; done
xdpyinfo >/dev/null
openbox >"$runtime/logs/openbox.log" 2>&1 &
pids+=("$!")
x11vnc -display "$DISPLAY" -auth "$XAUTHORITY" -rfbport "$vnc_port" -localhost -nopw -forever -shared -noxdamage >"$runtime/logs/vnc.log" 2>&1 &
pids+=("$!")
websockify --web="$novnc" "127.0.0.1:$web_port" "127.0.0.1:$vnc_port" >"$runtime/logs/websockify.log" 2>&1 &
pids+=("$!")
scripts/remote-ui/open-configurator.sh >"$runtime/logs/configurator.log" 2>&1 &
pids+=("$!")
echo "SOMA remote desktop: $DISPLAY, loopback $web_port. Use SSH forwarding."
wait "${pids[0]}"
