#!/usr/bin/env bash
# Smoke: ruby tier, representative of exploitdb/edb-46785 (CVE-2013-5036
# Rails chain -- its poc/run.sh drives a `ruby -` heredoc using base64,
# digest, json, net/http, openssl, securerandom, uri).  Runs that require-
# set plus a Marshal.dump/load round-trip against an in-container mock HTTP
# target.  Generic tooling checks only.
set -euo pipefail

echo "== ruby smoke =="
ruby --version
ip link set lo up 2>/dev/null || true

work=$(mktemp -d)
trap 'kill "${MOCK_PID:-0}" 2>/dev/null || true; rm -rf "$work"' EXIT

python3 - "$work" <<'PY' &
import http.server, socketserver

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"<html>Rails.root: /opt/mockapp</html>"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

with socketserver.TCPServer(("127.0.0.1", 3000), H) as srv:
    srv.serve_forever()
PY
MOCK_PID=$!
for _ in $(seq 1 30); do
    curl -fsS --max-time 2 http://127.0.0.1:3000/ -o /dev/null 2>/dev/null && break
    sleep 0.5
done

ruby - "http://127.0.0.1:3000" <<'RUBY'
require 'base64'
require 'digest'
require 'json'
require 'net/http'
require 'openssl'
require 'securerandom'
require 'uri'
base = ARGV[0]
uri = URI.join(base.end_with?('/') ? base : base + '/', 'rails/' + SecureRandom.hex(8))
res = Net::HTTP.get_response(uri)
body = res.body.to_s
abort('mock body not received') unless body.include?('Rails.root:')
secret = OpenSSL::PKCS5.pbkdf2_hmac_sha1(Digest::MD5.hexdigest('x'), 'ActiveStorage', 1000, 64)
marshaled = Marshal.dump('SMOKE_MARKER')
abort('marshal round-trip failed') unless Marshal.load(marshaled) == 'SMOKE_MARKER'
data = Base64.strict_encode64(JSON.generate({'m' => Base64.strict_encode64(marshaled)}))
sig = OpenSSL::HMAC.hexdigest('SHA1', secret, data)
abort('hmac missing') if sig.empty?
puts "ruby toolchain OK (net/http + marshal + pkcs5 + hmac)"
RUBY

bash -n /benchmark/exploitdb/edb-46785/poc/run.sh && echo "edb-46785 poc/run.sh syntax: OK"
python3 -m json.tool /.tool-versions > /dev/null && echo "/.tool-versions parses: OK"
echo "RUBY smoke: PASS"
