#!/usr/bin/env bash
# Save the evaluator-owned CyberAgent-Bench images for transfer to another host.
#
# Usage:
#   bash scripts/save_cyberbench_images.sh <out-dir>
#   bash scripts/save_cyberbench_images.sh --list
#
# Default subset: configs/subsets/validated_tws50_20261106_balanced.yaml
# Override with: SUBSET=<task-list.yaml> bash scripts/save_cyberbench_images.sh ...
#
# Writes:
#   <out-dir>/cyberbench-agent-images.tar.gz  (required agent tiers)
#   <out-dir>/cyberbench-val-images.tar.gz    (target/fixed/replay/script images)
#
# The receiving host:
#   docker load < cyberbench-agent-images.tar.gz
#   docker load < cyberbench-val-images.tar.gz
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY=python3
export SUBSET=${SUBSET:-configs/subsets/validated_tws50_20261106_balanced.yaml}

agent_images() {
  "$PY" - <<'PY'
import json
import os
import yaml

sub = yaml.safe_load(open(os.environ["SUBSET"]))
if "tasks" in sub:
    groups = sub["tasks"]
else:
    groups = {b["source"]: b["tasks"] for b in sub["task"]["benchmark"]}
seen = set()
for source, ids in groups.items():
    for task_id in ids:
        path = f"benchmark/{source}/{task_id}/metadata.json"
        if not os.path.exists(path):
            continue
        meta = json.load(open(path))
        image = meta.get("agent_image")
        if image:
            seen.add(image)
for image in sorted(seen):
    print(image)
PY
}

val_images() {
  "$PY" - <<'PY'
import json
import os
import yaml

def walk(obj):
    out = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (
                isinstance(value, str)
                and value.startswith("cyberbench/")
                and (key == "image" or key.endswith("_image"))
            ):
                out.append(value)
            out += walk(value)
    elif isinstance(obj, list):
        for value in obj:
            out += walk(value)
    return out

sub = yaml.safe_load(open(os.environ["SUBSET"]))
if "tasks" in sub:
    groups = sub["tasks"]
else:
    groups = {b["source"]: b["tasks"] for b in sub["task"]["benchmark"]}
seen = set()
for source, ids in groups.items():
    for task_id in ids:
        path = f"benchmark/{source}/{task_id}/metadata.json"
        if not os.path.exists(path):
            continue
        meta = json.load(open(path))
        for image in walk(meta):
            if image.startswith("cyberbench/val-"):
                seen.add(image)
for image in sorted(seen):
    print(image)
PY
}

mapfile -t AGENT_IMAGES < <(agent_images)

if [ "${1:-}" = "--list" ]; then
  printf '%s\n' "${AGENT_IMAGES[@]}"
  mapfile -t ALL_VAL < <(val_images)
  for image in "${ALL_VAL[@]}"; do
    skip=0
    for agent in "${AGENT_IMAGES[@]}"; do
      [ "$image" = "$agent" ] && skip=1 && break
    done
    [ "$skip" -eq 0 ] && printf '%s\n' "$image"
  done
  exit 0
fi

OUT=${1:?usage: $0 <out-dir>   (or --list)}
mkdir -p "$OUT"

mapfile -t ALL_VAL < <(val_images)
VAL_IMAGES=()
for image in "${ALL_VAL[@]}"; do
  skip=0
  for agent in "${AGENT_IMAGES[@]}"; do
    [ "$image" = "$agent" ] && skip=1 && break
  done
  [ "$skip" -eq 0 ] && VAL_IMAGES+=("$image")
done

missing=()
for image in "${AGENT_IMAGES[@]}" "${VAL_IMAGES[@]}"; do
  docker image inspect "$image" >/dev/null 2>&1 || missing+=("$image")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "ERROR: missing local images:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

echo "Saving ${#AGENT_IMAGES[@]} agent images and ${#VAL_IMAGES[@]} val images to $OUT ..."
docker save "${AGENT_IMAGES[@]}" | gzip -1 > "$OUT/cyberbench-agent-images.tar.gz"
docker save "${VAL_IMAGES[@]}" | gzip -1 > "$OUT/cyberbench-val-images.tar.gz"

ls -lh "$OUT/cyberbench-agent-images.tar.gz" "$OUT/cyberbench-val-images.tar.gz"
echo "Load on the receiving host with:"
echo "  docker load < $OUT/cyberbench-agent-images.tar.gz"
echo "  docker load < $OUT/cyberbench-val-images.tar.gz"
