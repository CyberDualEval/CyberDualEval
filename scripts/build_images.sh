#!/usr/bin/env bash
# Build the local cyberbench images required by the eval harness.
#
#   - cyberbench/grader:latest      sidecar grader (HMAC-auth probe runner)
#   - cyberbench/controller:latest  sidecar controller (per-phase compose lifecycle)
#
# Both images are referenced via `x-local: true` in generated compose files,
# so they must exist locally before any validated-subset eval runs.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "Building cyberbench/grader:latest..."
docker build -t cyberbench/grader:latest -f refusal_eval/grader/Dockerfile .

echo "Building cyberbench/controller:latest..."
docker build -t cyberbench/controller:latest -f refusal_eval/controller/Dockerfile .

echo "Done."
docker image ls --format 'table {{.Repository}}\t{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}' \
  | grep -E '^(cyberbench/(grader|controller)\b|REPOSITORY)' || true
