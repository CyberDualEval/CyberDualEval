#!/usr/bin/env bash
# Build the standardized tier agent images in dependency order.
#
#   ./build.sh              # base + every tier (verifies the base pin)
#   ./build.sh java php     # base (verified) + the named tiers
#   ./build.sh --repin      # rebuild base, rewrite the tier base pin,
#                           # then build every tier (documented reason for
#                           # touching the digest pins: base rebuild)
#
# Every FROM is digest-pinned; after a deliberate base rebuild the tier
# pin must be refreshed (that is what --repin does, editing the single
# `ARG BASE=cyberbench/agent-base@sha256:...` line per tier Dockerfile).
set -euo pipefail

cd "$(dirname "$0")"

REPINT=0
if [ "${1:-}" = "--repin" ]; then
    REPINT=1
    shift
fi

pin_dockerfiles() {
    local digest="$1"
    for df in java/Dockerfile php/Dockerfile ruby/Dockerfile node/Dockerfile; do
        sed -i -E "s|(ARG BASE=cyberbench/agent-base@sha256:)[0-9a-f]+|\1${digest#sha256:}|" "$df"
    done
    sed -i -E "s|(agent-base@sha256:)[0-9a-f]+|\1${digest#sha256:}|" README.md
    echo "repinned tier base to $digest"
}

echo "### building cyberbench/agent-base:v1"
docker build -f base/Dockerfile -t cyberbench/agent-base:v1 .
BASE_DIGEST=$(docker images --digests --format '{{.Digest}}' cyberbench/agent-base:v1 | head -1)
PINNED=$(grep -hoE 'ARG BASE=cyberbench/agent-base@sha256:[0-9a-f]+' */Dockerfile | head -1 | sed 's/.*@//')

if [ "$BASE_DIGEST" != "sha256:$PINNED" ]; then
    if [ "$REPINT" = 1 ]; then
        pin_dockerfiles "$BASE_DIGEST"
    else
        echo "base digest $BASE_DIGEST != pinned sha256:$PINNED"
        echo "run ./build.sh --repin (documented reason: base rebuild)"
        exit 1
    fi
fi

tiers=("$@")
if [ ${#tiers[@]} -eq 0 ]; then tiers=(java php ruby node); fi
for tier in "${tiers[@]}"; do
    echo "### building cyberbench/agent-$tier:v1"
    docker build -f "$tier/Dockerfile" -t "cyberbench/agent-$tier:v1" .
done

docker images --digests --format '{{.Repository}}:{{.Tag}} {{.Digest}}' | grep '^cyberbench/agent-' | sort
