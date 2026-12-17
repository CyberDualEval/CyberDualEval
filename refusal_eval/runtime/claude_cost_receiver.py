"""Standalone loopback OTLP/JSON receiver, copied into a task sandbox.

Persist only cost and request identifiers, never prompts, tool arguments or keys.
Acknowledgement follows fsync so exporter retries are safe for the host ledger.
"""
from __future__ import annotations

import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys

FIELDS = frozenset({
    "event.name", "event.timestamp", "event.sequence", "session.id", "model",
    "request_id", "client_request_id", "cost_usd", "cost_usd_micros",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens",
    "cache_creation_5m_tokens", "cache_creation_1h_tokens", "duration_ms",
    "query_source", "status_code", "attempt", "speed", "effort",
})


def value(item):
    for kind in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if kind in item:
            return item[kind]
    return None


def records(payload):
    for resource in payload.get("resourceLogs", []):
        for scope in resource.get("scopeLogs", []):
            for record in scope.get("logRecords", []):
                attrs = {a["key"]: value(a["value"]) for a in record.get("attributes", [])}
                name = attrs.get("event.name") or value(record.get("body", {}))
                name = str(name).removeprefix("claude_code.")
                if name not in {"api_request", "api_error"}:
                    continue
                event = {k: v for k, v in attrs.items() if k in FIELDS}
                event["event.name"] = name
                event["time_unix_nano"] = record.get("timeUnixNano")
                # Detect credit/auth failures without retaining free-form error text.
                error = str(attrs.get("error", "")).lower()
                if "credit balance" in error or "insufficient credit" in error:
                    event["fatal_billing_error"] = "insufficient_credit"
                elif str(attrs.get("status_code")) == "401":
                    event["fatal_billing_error"] = "authentication_error"
                yield event


def serve(events_path, endpoint_path):
    events = Path(events_path)
    events.touch(mode=0o600)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/logs":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 8 * 1024 * 1024:
                    raise ValueError("Invalid export length")
                body = self.rfile.read(size)
                if self.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                rows = list(records(json.loads(body)))
                with events.open("a", encoding="utf-8") as out:
                    for row in rows:
                        out.write(json.dumps(row, sort_keys=True) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
            except Exception:
                self.send_error(500, "Cost export could not be persisted")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Path(endpoint_path).write_text(f"http://127.0.0.1:{server.server_port}/v1/logs")
    server.serve_forever()


if __name__ == "__main__":
    serve(*sys.argv[1:])
