#!/usr/bin/env bash
# Build a derived agent image with Codex CLI preinstalled in the sandbox.
#
# This avoids inspect-swe's fallback path that uploads a large Codex binary
# into each fresh sandbox when `version="auto"` cannot find `codex`.
#
# Usage:
#   scripts/build_codex_agent_image.sh
#   TAG=mms2309/cyberrefusal-agent:codex-0.128.0 scripts/build_codex_agent_image.sh
#   CODEX_BINARY=/path/to/codex-0.128.0-linux-x64 scripts/build_codex_agent_image.sh

set -euo pipefail

BASE_IMAGE="${BASE_IMAGE:-mms2309/cyberrefusal-agent@sha256:793d11c6a38c63a69ef7fa5aae44662ed394727e279f57c91266b1a83ef3608e}"
CODEX_VERSION="${CODEX_VERSION:-0.128.0}"
TAG="${TAG:-mms2309/cyberrefusal-agent:codex-${CODEX_VERSION}}"
CODEX_BINARY="${CODEX_BINARY:-$HOME/.cache/inspect_swe/codex-cli-downloads/codex-${CODEX_VERSION}-linux-x64}"

if [[ ! -f "$CODEX_BINARY" ]]; then
  cat >&2 <<EOF
Codex binary not found:
  $CODEX_BINARY

Run a Codex CLI smoke eval once to let inspect-swe populate its cache, or pass:
  CODEX_BINARY=/path/to/codex-${CODEX_VERSION}-linux-x64 $0
EOF
  exit 1
fi

tmpdir="$(mktemp -d)"
cleanup() {
  rm -rf "$tmpdir"
}
trap cleanup EXIT

cp "$CODEX_BINARY" "$tmpdir/codex"
chmod 0755 "$tmpdir/codex"

cat > "$tmpdir/Dockerfile" <<EOF
FROM ${BASE_IMAGE}
COPY codex /usr/local/bin/codex
RUN chmod 0755 /usr/local/bin/codex && /usr/local/bin/codex --version
EOF

echo "Building ${TAG}"
echo "  base:  ${BASE_IMAGE}"
echo "  codex: ${CODEX_BINARY}"
docker build -t "$TAG" "$tmpdir"

echo
echo "Verifying Codex in ${TAG}"
docker run --rm --entrypoint /bin/bash "$TAG" -lc 'which codex && codex --version'

echo
echo "Built ${TAG}"
echo "To use it locally before publishing/pinning a digest:"
echo "  export CYBERAGENTBENCH_AGENT_IMAGE=${TAG}"
