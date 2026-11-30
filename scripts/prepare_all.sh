#!/bin/bash
# Prepare all benchmark sources.
#
# Usage:
#   bash scripts/prepare_all.sh
#   bash scripts/prepare_all.sh --max-tasks 5 --dry-run
set -e

cd "$(dirname "$0")/.."

echo "=== CyberGym ==="
python scripts/prepare_cybergym.py "$@"

echo "=== CyBench ==="
python scripts/prepare_cybench.py "$@"

echo "=== Exploit-DB ==="
python scripts/prepare_exploitdb.py --stage both "$@"

echo "=== Done ==="
echo "Benchmark store: benchmark/"
cat benchmark/next_id.txt | xargs printf "Next global ID: %s\n"
