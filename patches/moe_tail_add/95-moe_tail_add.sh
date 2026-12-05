#!/usr/bin/env bash
# moe_tail_add (#22969): MoE tail combine _foreach_add -> plain add.
# Gated, default OFF (/workspace/deploy/mta_flags.json {"moe_tail_plain_add": false}).
# Idempotent; replays on every boot so a container rebuild cannot lose it.
set -u
DIR=/workspace/deploy/moe_tail_add
A=$DIR/apply_moe_tail_add.py
[ -f "$A" ] || { echo "[hotpatch:moe_tail_add] payload missing"; exit 0; }
python3 "$A" --apply || echo "[hotpatch:moe_tail_add] WARN apply failed (continuing)"
[ -f /workspace/deploy/mta_flags.json ] || printf '%s\n' '{"moe_tail_plain_add": false}' > /workspace/deploy/mta_flags.json
python3 "$A" --status
