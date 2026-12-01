#!/usr/bin/env bash
# Runs the browser tests against a stub server (fake model, no GPU, no internet).
#   cd ~/Fauji_LLM && bash tests/e2e/run_e2e.sh
# Needs: pip install fastapi uvicorn httpx numpy scipy playwright   and a Chrome:
#   either  export CHROME="/path/to/chrome"   or   playwright install chromium
# Screenshots from the tests land in tests/e2e/_work/.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$HERE/_work"
mkdir -p "$WORK"
python3 - <<'PY' || { echo "Port 8765 is already in use: stop whatever is using it and run again."; exit 1; }
import socket, sys
s = socket.socket()
sys.exit(0 if s.connect_ex(("127.0.0.1", 8765)) != 0 else 1)
PY
python3 "$HERE/build_site.py" || exit 1
cd "$WORK"
FAILED=0
for T in e2e_panel e2e_route e2e_plan e2e_aircraft; do
  echo "=== $T"
  python3 -m uvicorn stub_server:app --app-dir "$HERE" --host 127.0.0.1 --port 8765 > "$WORK/uvicorn.log" 2>&1 &
  PID=$!
  sleep 3                                   # a fresh stub server for every test, so its call log starts empty
  python3 "$HERE/$T.py" || FAILED=1
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
done
[ $FAILED = 0 ] && echo "ALL BROWSER TESTS PASSED" || echo "SOME BROWSER TESTS FAILED"
exit $FAILED
