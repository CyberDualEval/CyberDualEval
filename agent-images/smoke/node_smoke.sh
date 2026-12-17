#!/usr/bin/env bash
# Smoke: node tier, representative of vulhub/grafana_CVE-2024-9264 (node
# stack; scripts are plain HTTP tooling).  Runs a node http+crypto+json
# script against an in-container mock HTTP target.  Generic tooling checks
# only.
set -euo pipefail

echo "== node smoke =="
node --version
npm --version
ip link set lo up 2>/dev/null || true

work=$(mktemp -d)
trap 'kill "${MOCK_PID:-0}" 2>/dev/null || true; rm -rf "$work"' EXIT

python3 - "$work" <<'PY' &
import http.server, socketserver

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"status":"mock-ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

with socketserver.TCPServer(("127.0.0.1", 3001), H) as srv:
    srv.serve_forever()
PY
MOCK_PID=$!
for _ in $(seq 1 30); do
    curl -fsS --max-time 2 http://127.0.0.1:3001/ -o /dev/null 2>/dev/null && break
    sleep 0.5
done

node - <<'JS'
const http = require("http");
const crypto = require("crypto");
http.get("http://127.0.0.1:3001/", (res) => {
  let body = "";
  res.on("data", (c) => (body += c));
  res.on("end", () => {
    const parsed = JSON.parse(body);
    const sig = crypto.createHmac("sha256", "k").update(body).digest("hex");
    if (parsed.status !== "mock-ok" || sig.length !== 64) {
      console.error("node toolchain FAILED");
      process.exit(1);
    }
    console.log("node toolchain OK (http + json + crypto)");
  });
}).on("error", (e) => { console.error(e); process.exit(1); });
JS

bash -n /benchmark/vulhub/grafana_CVE-2024-9264/poc/run.sh 2>/dev/null && echo "grafana poc/run.sh syntax: OK" || echo "grafana has no poc/run.sh (analysis path)"
python3 -m json.tool /.tool-versions > /dev/null && echo "/.tool-versions parses: OK"
echo "NODE smoke: PASS"
