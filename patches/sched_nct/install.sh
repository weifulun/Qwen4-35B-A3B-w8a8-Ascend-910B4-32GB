#!/usr/bin/env bash
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); CT=${CT:-qwen38-flash-next}
HOSTDEPLOY=${HOSTDEPLOY:-/data/qwen38-flash-deploy}; INNER=/workspace/deploy/sched_nct
FLAG="$HOSTDEPLOY/snct_flags.json"
[ "$HERE" != "$HOSTDEPLOY/sched_nct" ] && { mkdir -p "$HOSTDEPLOY/sched_nct"; cp -a "$HERE/." "$HOSTDEPLOY/sched_nct/"; }
docker ps --format '{{.Names}}' | grep -qx "$CT" || { echo "[snct] container not running"; exit 2; }
[ -f "$FLAG" ] || { printf '%s\n' '{"sched_nct": false}' > "$FLAG"; }
docker exec "$CT" python3 "$INNER/apply_sched_nct.py" --apply || exit 3
docker exec "$CT" python3 "$INNER/apply_sched_nct.py" --status
echo "[snct] installed (flag OFF). Enable: bash toggle.sh on"
