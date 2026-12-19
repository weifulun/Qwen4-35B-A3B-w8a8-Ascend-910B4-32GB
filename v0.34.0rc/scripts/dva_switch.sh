#!/usr/bin/env bash
# dva_switch.sh — 109 host helper for DVA Phase-2a capacity mode vs DVA-off(v3-ish) vs full rollback.
#
# Usage (on 109 host, /data/qwen4-034-deploy/dvakv_phase2a/tools/dva_switch.sh):
#   dva_switch.sh status
#   dva_switch.sh on   [--hbm N] [--dva-gb N] [--gdn N] [--ple N] [--kv-mode N] [--ssm-bf16|--no-ssm-bf16] [--restart]
#   dva_switch.sh off  [--ssm-bf16|--no-ssm-bf16] [--restart]
#   dva_switch.sh rollback [--restart]
#
# Semantics:
#   on        set QWEN4_QSA_DVA_OFFLOAD=1 (keeps DVA source patches/hooks/shim installed); optionally edit
#             HBM_BLOCKS/GDN/PLE/KV_MODE and the --mamba-ssm-cache-dtype bfloat16 flag.
#   off       set QWEN4_QSA_DVA_OFFLOAD=0 in the same installed stack. qsa_dva_plugin hooks are opt-in
#             (qsa_dva_plugin.py:101-102 + hook guard) so the plugin is NOT imported -> strict no-op;
#             source-level patches (15 DVA patches, e.g. native layernorm / cache_config changes) remain,
#             so verify KV/metrics after restart. Use rollback for the byte-exact v3 stack.
#   rollback  full restore of 109 final stack: wrapper --ops all --revert (16 files + .orig_c3), restore
#             hook __init__.py files + 0-byte libmf_hybm_accoffload.so from backups, restore
#             start.sh/model.env.pre_phase2a, clear torch_compile_cache, restart. Keeps /opt/qsa_dva
#             and source tar backups on host for forensics/re-enable.
#   --restart clears /data/qwen4-034-deploy/cache/vllm/torch_compile_cache and docker restarts the
#             container; it does NOT wait for health (use: for i in $(seq 1 180); do curl ...; done).
#
# NOTE: for DVA=on the HBM_BLOCKS value must match available KV memory: B_max = floor((avail - fixed)/(l1_per_block+hbm_per_block)).
#   phase2a mode1 INT8_G32, GDN864/PLE512/scratch640, avail 18,575,040,640B:
#     ssm fp32 : HBM_BLOCKS=2800 -> ~2.10M tokens / 2.01x@1M
#     ssm bf16 : HBM_BLOCKS=3000 -> ~2.25M tokens / 2.15x@1M  (after 108 ssm-bf16 retained; needs --mamba-ssm-cache-dtype bfloat16)
#   Do NOT use 99999: plugin fixed_hbm charges req_l1_blocks*l1_per_block -> avail collapses.
set -euo pipefail
DEPLOY_DIR="${DEPLOY_DIR:-/data/qwen4-034-deploy}"
CONTAINER="${CONTAINER:-qwen4-35b-a3b-w8a8}"
BACKUP="${BACKUP:-$DEPLOY_DIR/dvakv_phase2a/backup}"
TOOLS="${TOOLS:-$DEPLOY_DIR/dvakv_phase2a/tools}"
START="$DEPLOY_DIR/start.sh"
MODELENV="$DEPLOY_DIR/model.env"
CACHE="$DEPLOY_DIR/cache/vllm/torch_compile_cache"

ensure_hugepages() {
  local off gb pages cur
  off=$(grep -oP '^export QWEN4_QSA_DVA_OFFLOAD=\K[0-9]+' "$START" | tail -1 || true)
  gb=$(grep -oP '^export QWEN4_QSA_DVA_GB=\K[0-9]+' "$START" | tail -1 || true)
  if [ "${off:-0}" = "1" ] && [ "${gb:-0}" -gt 0 ]; then
    pages=$(( (gb * 8 + 2) * 512 ))
    cur=$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 0)
    if [ "$cur" -lt "$pages" ]; then
      echo "[dva_switch] increasing hugepages $cur -> $pages (DVA_GB=$gb, 8 ranks, +2GiB margin)"
      echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
      sysctl -w "vm.nr_hugepages=$pages" >/dev/null
    fi
    echo "[dva_switch] hugepages: $(awk '/HugePages_(Total|Free):/{printf "%s ", $0}' /proc/meminfo)"
  fi
}

restart_now() {
  ensure_hugepages
  echo "[dva_switch] clearing $CACHE"
  rm -rf "$CACHE"
  echo "[dva_switch] docker restart $CONTAINER at $(date +%T)"
  docker restart "$CONTAINER" >/dev/null
  echo "[dva_switch] restarted; poll: for i in \$(seq 1 180); do c=\$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8088/health); echo \"\$(date +%T) health=\$c\"; [ \"\$c\" = 200 ] && break; sleep 10; done"
}

edit_start() {  # python helper: mode on|off, optional VAR=val pairs
  python3 - "$START" "$@" <<'PY'
import pathlib, re, sys, hashlib
p = pathlib.Path(sys.argv[1])
mode = sys.argv[2]
kv = dict(a.split('=', 1) for a in sys.argv[3:])
s = p.read_text()
print('[dva_switch] start.sh pre_sha', hashlib.sha256(s.encode()).hexdigest())
marker = '# [dvakv phase2a]'
block_re = re.compile(r'(?ms)^# \[dvakv phase2a\].*?(?=^exec vllm serve )')
if mode == 'on':
    if marker not in s:
        hbm = kv.get('HBM_BLOCKS', '2800')
        block = f'''# [dvakv phase2a] QSA Tiered DVA pure-HBM compressed KV (KV_MODE=1 INT8_G32; DVA_GB=0)
export QWEN4_QSA_DVA_OFFLOAD=1
export QWEN4_QSA_DVA_GB={kv.get('DVA_GB','0')}
export QWEN4_QSA_DVA_HBM_BLOCKS={hbm}
export QWEN4_QSA_KV_MODE={kv.get('KV_MODE','1')}
export QWEN4_QSA_DVA_SCRATCH_ROWS=256
export QWEN4_QSA_DVA_SCRATCH_MB=640
export QWEN4_QSA_DVA_GDN_BLOCKS={kv.get('GDN_BLOCKS','864')}
export QWEN4_QSA_DVA_PLE_BLOCKS={kv.get('PLE_BLOCKS','512')}
export QWEN4_QSA_DVA_DRAFT_BLOCKS=1536
export QWEN4_QSA_DVA_SOC=ascend910b4
'''
        s = s.replace('exec vllm serve ', block + 'exec vllm serve ', 1)
    else:
        s = s.replace('export QWEN4_QSA_DVA_OFFLOAD=0', 'export QWEN4_QSA_DVA_OFFLOAD=1')
        for k, v in kv.items():
            if k in ('HBM_BLOCKS', 'GDN_BLOCKS', 'PLE_BLOCKS'):
                s = re.sub(r'^export QWEN4_QSA_DVA_%s=\S+$' % k, 'export QWEN4_QSA_DVA_%s=%s' % (k, v), s, flags=re.M)
            elif k == 'KV_MODE':
                s = re.sub(r'^export QWEN4_QSA_KV_MODE=\S+$', 'export QWEN4_QSA_KV_MODE=%s' % v, s, flags=re.M)
            elif k == 'DVA_GB':
                s = re.sub(r'^export QWEN4_QSA_DVA_GB=\S+$', 'export QWEN4_QSA_DVA_GB=%s' % v, s, flags=re.M)
elif mode == 'off':
    if marker in s:
        s = s.replace('export QWEN4_QSA_DVA_OFFLOAD=1', 'export QWEN4_QSA_DVA_OFFLOAD=0')
    else:
        print('[dva_switch] no [dvakv phase2a] block; plugin env absent (hooks opt-in => already off)')
elif mode == 'ssmbf16':
    pass
else:
    raise SystemExit('bad mode ' + mode)
if 'ssm' in kv:
    flag = '  --mamba-ssm-cache-dtype bfloat16 \\\n'
    # remove any existing mamba-ssm-cache-dtype line, then re-add if wanted
    s = re.sub(r'^  --mamba-ssm-cache-dtype \S+ \\\n', '', s, flags=re.M)
    if kv['ssm'] == '1':
        if '  --block-size "$BLOCK_SIZE" \\\n' not in s:
            raise SystemExit('block-size anchor missing')
        s = s.replace('  --block-size "$BLOCK_SIZE" \\\n', '  --block-size "$BLOCK_SIZE" \\\n' + flag, 1)
p.write_text(s)
print('[dva_switch] start.sh post_sha', hashlib.sha256(s.encode()).hexdigest())
PY
}

show_status() {
  echo "=== $START (dvakv phase2a block + ssm flag) ==="
  grep -nE '\[dvakv phase2a\]|QWEN4_QSA_DVA_|QWEN4_QSA_KV_MODE|mamba-ssm-cache-dtype' "$START" || true
  echo "=== hashes ==="; sha256sum "$START" "$MODELENV" 2>/dev/null || true
  echo "=== health ==="; curl -s -o /dev/null -w 'health=%{http_code}\n' --max-time 4 http://127.0.0.1:8088/health || true
  echo "=== hugepages ==="; awk '/HugePages_(Total|Free):/{print}' /proc/meminfo 2>/dev/null || true
  echo "=== container DVA state ==="
  docker exec "$CONTAINER" bash -lc 'ls -d /opt/qsa_dva >/dev/null 2>&1 && echo opt_qsa_dva=present || echo opt_qsa_dva=absent; ls -la /usr/local/python3.12.13/lib/python3.12/site-packages/memfabric_hybrid/lib/libmf_hybm_accoffload.so 2>/dev/null | awk "{print \$5, \$9}"; test -f /vllm-workspace/.q4_dflash2_phase1/state.json && echo phase_patch_manifest=present || echo phase_patch_manifest=absent; grep -c "qsa_dva_plugin" /vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/__init__.py /vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/__init__.py 2>/dev/null' || true
}

case "${1:-status}" in
  status) show_status ;;
  on|off)
    MODE_ARG="$1"; shift || true
    RESTART=0; declare -a KV=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --restart) RESTART=1; shift ;;
        --ssm-bf16) KV+=(ssm=1); shift ;;
        --no-ssm-bf16) KV+=(ssm=0); shift ;;
        --hbm) KV+=(HBM_BLOCKS="$2"); shift 2 ;;
        --dva-gb) KV+=(DVA_GB="$2"); shift 2 ;;
        --gdn) KV+=(GDN_BLOCKS="$2"); shift 2 ;;
        --ple) KV+=(PLE_BLOCKS="$2"); shift 2 ;;
        --kv-mode) KV+=(KV_MODE="$2"); shift 2 ;;
        *) echo "unknown arg $1" >&2; exit 2 ;;
      esac
    done
    cp -a "$START" "$BACKUP/start.sh.before_switch_$(date +%Y%m%d-%H%M%S)"
    edit_start "$MODE_ARG" "${KV[@]}"
    if [ "$RESTART" = 1 ]; then restart_now; fi
    ;;
  rollback)
    RESTART=0; [ "${2:-}" = "--restart" ] && RESTART=1
    echo "[dva_switch] full rollback to v3 final stack"
    docker exec "$CONTAINER" bash -lc 'Q4_WS=/vllm-workspace Q4_C3_SCRIPT=/workspace/deploy/apply_c3_mtp_hidden_copy.py python3 /workspace/deploy/dvakv_phase2a/tools/apply_dflash2_phase1.py --ops all --patch-script /opt/qsa_dva/scripts/apply_qwen4_opt_patches.py --revert' 2>&1 | tail -5 || true
    [ -f "$BACKUP/patch_platform_init.py.orig" ] && docker cp "$BACKUP/patch_platform_init.py.orig" "$CONTAINER:/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/__init__.py"
    [ -f "$BACKUP/patch_worker_init.py.orig" ] && docker cp "$BACKUP/patch_worker_init.py.orig" "$CONTAINER:/vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/__init__.py"
    [ -f "$BACKUP/libmf_hybm_accoffload.so.orig0B" ] && docker cp "$BACKUP/libmf_hybm_accoffload.so.orig0B" "$CONTAINER:/usr/local/python3.12.13/lib/python3.12/site-packages/memfabric_hybrid/lib/libmf_hybm_accoffload.so"
    docker exec "$CONTAINER" bash -lc 'rm -f /vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/gate.py; rm -rf /tmp/qsa_dva_cache' || true
    cp -a "$BACKUP/start.sh.pre_phase2a" "$START"
    cp -a "$BACKUP/model.env.pre_phase2a" "$MODELENV"
    echo "[dva_switch] restored start.sh/model.env; hashes:"; sha256sum "$START" "$MODELENV"
    echo "[dva_switch] NOTE: host hugepages are not freed automatically; after verifying v3 health run: sysctl -w vm.nr_hugepages=0 (if DVA will not be re-enabled before host reboot)"
    if [ "$RESTART" = 1 ]; then restart_now; fi
    ;;
  *) echo "usage: $0 status|on|off|rollback [opts]" >&2; exit 2 ;;
esac
