#!/usr/bin/env bash
set -uo pipefail
HOSTDEPLOY=${HOSTDEPLOY:-/data/qwen38-flash-deploy}; F="$HOSTDEPLOY/snct_flags.json"
[ -f "$F" ] || printf '%s\n' '{"sched_nct": false}' > "$F"
case "${1:-show}" in
  on)  printf '%s\n' '{"sched_nct": true}'  > "$F";;
  off) printf '%s\n' '{"sched_nct": false}' > "$F";;
  show) ;;
  *) echo "usage: toggle.sh on|off|show"; exit 2;;
esac
echo "[snct] $F: $(cat "$F")   (effective at next restart)"
