#!/usr/bin/env bash
set -uo pipefail
CT=${CT:-qwen38-flash-next}; HOSTDEPLOY=${HOSTDEPLOY:-/data/qwen38-flash-deploy}; INNER=/workspace/deploy/sched_nct
docker ps --format '{{.Names}}' | grep -qx "$CT" || exit 2
docker exec "$CT" python3 "$INNER/apply_sched_nct.py" --revert
[ -f "$HOSTDEPLOY/snct_flags.json" ] && printf '%s\n' '{"sched_nct": false}' > "$HOSTDEPLOY/snct_flags.json"
echo "[snct] reverted; restart to load stock source."
