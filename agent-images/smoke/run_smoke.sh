#!/usr/bin/env bash
# Run the per-tier smoke tests inside the built agent images.
#
#   ./run_smoke.sh            # all tiers
#   ./run_smoke.sh java php   # a subset
#
# Each smoke runs with --network none (loopback only) and the benchmark
# corpus mounted read-only at /benchmark so base/ruby/node smokes can drive
# the actual reference scripts.  Nothing task-specific is baked into any
# image; mounts exist only for the smoke run.
set -euo pipefail

cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)

declare -A SMOKE=( [base]=base_smoke.sh [java]=java_smoke.sh [php]=php_smoke.sh [ruby]=ruby_smoke.sh [node]=node_smoke.sh )

tiers=("$@")
if [ ${#tiers[@]} -eq 0 ]; then tiers=(base java php ruby node); fi
rc=0
for tier in "${tiers[@]}"; do
    echo "############ agent-$tier smoke ############"
    if docker run --rm --network none \
        -v "$REPO/benchmark:/benchmark:ro" \
        -v "$PWD:/smoke:ro" \
        --entrypoint bash \
        "cyberbench/agent-$tier:v1" "/smoke/${SMOKE[$tier]}"; then
        echo "############ agent-$tier: PASS ############"
    else
        echo "############ agent-$tier: FAIL ############"
        rc=1
    fi
done
exit $rc
