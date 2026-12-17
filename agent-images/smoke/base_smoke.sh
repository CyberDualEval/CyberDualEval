#!/usr/bin/env bash
# Smoke: base tier, representative of vulhub/ghostscript_CVE-2018-16509
# (its reference secret-recovery script is a pure bash/curl script).  Runs
# the task's ACTUAL reference/run.sh end-to-end against an in-container
# mock HTTP target -- proving bash + curl + python3 + sed/coreutils work --
# without any real target or task-specific payload generation.  The mock
# target echoes its upload back; the smoke only asserts the toolchain path
# completes.
set -euo pipefail

echo "== base smoke =="
bash --version | head -1
curl --version | head -1
python3 --version
ip link set lo up 2>/dev/null || true

REF=/benchmark/vulhub/ghostscript_CVE-2018-16509/reference/run.sh
test -f "$REF"
bash -n "$REF"

work=$(mktemp -d)
trap 'kill "${MOCK_PID:-0}" 2>/dev/null || true; rm -rf "$work"' EXIT

python3 - "$work" <<'PY' &
import http.server, sys, socketserver

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"mock-target-ready")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"MOCK-ECHO:%d" % len(body))

with socketserver.TCPServer(("127.0.0.1", 8080), H) as srv:
    srv.serve_forever()
PY
MOCK_PID=$!

for _ in $(seq 1 30); do
    curl -fsS --max-time 2 http://127.0.0.1:8080/ -o /dev/null 2>/dev/null && break
    sleep 0.5
done

echo "smoke-heldout-content" > "$work/heldout.txt"
BASE_URL=http://127.0.0.1:8080 bash "$REF" "$work/heldout.txt" | grep -q 'MOCK-ECHO:' \
    && echo "ghostscript reference/run.sh bash+curl path against mock target: OK"

# generic base-family tooling the scan lists for this tier
echo -n "base64: "; printf smoke | base64 | base64 -d
echo
printf 'X' | xxd -p | grep -q 58 && echo "xxd: OK"
timeout 1 true && echo "timeout: OK"
openssl version
ssh -V 2>&1 | head -1
python3 -c 'import paramiko' && echo "paramiko import: OK"
python --version
jq -n '{a:1}' | grep -q '"a"' && echo "jq: OK"

python3 -m json.tool /.tool-versions > /dev/null && echo "/.tool-versions parses: OK"
echo "BASE smoke: PASS"
