#!/usr/bin/env bash
# One-click deploy for Qwen4-35B-A3B W8A8 (ModelSlim) on 8x Ascend 910B4 32GB
# vllm-ascend v0.34.0rc1 (vLLM 0.34.0)
#
# Mode (single supported deployment):
#   capacity  PGO image + patches + C19 FULL_AND_PIECEWISE/grid4096 + C20 + ssm-bf16
#             + QSA DVA tiered KV (L1 HBM BF16 + L2 Host DRAM WHT-4bit), DVA17/mode6
#             + vLLM native KV offload (--kv-offloading-size 256, 32 GiB/rank) + fastpath
#
# Usage (run on the HOST as root; needs docker + 8x /dev/davinci*):
#   bash deploy.sh --mode capacity --qsa-src /path/to/qwen4-ascend-dva-kv
#   bash deploy.sh --help
#
# The script is idempotent-ish for a fresh node; for an existing container it re-uses it
# via docker restart (never docker rm for capacity mode, otherwise the in-container DVA
# install would be lost).
set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="capacity"
IMAGE=""
NAME="qwen4-35b-a3b-w8a8"
MODEL_HOST="/data/models/Qwen4-35B-A3B-w8a8-mtp"
DEPLOY_DIR="/data/qwen4-034-deploy"
PORT="8088"
IP=""
NIC=""
QSA_SRC=""
DVA_GB="17"
HBM_BLOCKS="800"
KV_MODE="6"
GDN_BLOCKS="864"
PLE_BLOCKS="512"
SKIP_HUGEPAGES=0
SKIP_BUILD=0
DO_SMOKE=0
RECREATE=0

usage() {
  cat <<'EOF'
Usage: deploy.sh [options]

  --mode capacity            deploy mode (only capacity is supported; default)
  --image IMAGE              container image (default: quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler-pgo)
  --name NAME                container name (default: qwen4-35b-a3b-w8a8)
  --model-host DIR           host path of the W8A8 model dir (default: /data/models/Qwen4-35B-A3B-w8a8-mtp)
  --deploy-dir DIR           host deploy dir (default: /data/qwen4-034-deploy)
  --port PORT                served port (default: 8088)
  --ip IP                    host IP used for HCCL (default: auto-detect)
  --nic NIC                  network interface name (default: auto-detect)
  --qsa-src DIR              path to qwen4-ascend-dva-kv checkout (required for --mode capacity)
  --dva-gb N                 per-rank L2 Host-DRAM budget GiB (default 17; 8 = low-host-memory)
  --hbm-blocks N             L1 HBM hot KV blocks (default 800)
  --kv-mode N                DVA KV mode 0..6 (default 6 = HYB_K4V4)
  --skip-hugepages           do not touch vm.nr_hugepages (capacity mode only)
  --skip-build               skip build_kernels.sh (use upstream prebuilt/)
  --do-smoke                 run smoke_test.py after health
  --recreate                 docker rm -f an existing container first (DESTROYS capacity install)
  --help

See README.md for prerequisites (image, model, hugepages, upstream DVA repo).
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2;;
    --image) IMAGE="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --model-host) MODEL_HOST="$2"; shift 2;;
    --deploy-dir) DEPLOY_DIR="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --ip) IP="$2"; shift 2;;
    --nic) NIC="$2"; shift 2;;
    --qsa-src) QSA_SRC="$2"; shift 2;;
    --dva-gb) DVA_GB="$2"; shift 2;;
    --hbm-blocks) HBM_BLOCKS="$2"; shift 2;;
    --kv-mode) KV_MODE="$2"; shift 2;;
    --skip-hugepages) SKIP_HUGEPAGES=1; shift;;
    --skip-build) SKIP_BUILD=1; shift;;
    --do-smoke) DO_SMOKE=1; shift;;
    --recreate) RECREATE=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "unknown option: $1" >&2; usage; exit 2;;
  esac
done

if [ "$MODE" != "capacity" ]; then echo "only --mode capacity is supported (the speed mode was removed)" >&2; exit 2; fi
if [ -z "$IMAGE" ]; then
  if [ "$MODE" = "capacity" ]; then
    IMAGE="quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler-pgo"
  fi
fi

say() { printf '\033[1m[deploy]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[deploy][FAIL]\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = "0" ] || die "must run as root (sysctl/docker)"
command -v docker >/dev/null || die "docker not found"
for i in 0 1 2 3 4 5 6 7; do [ -e "/dev/davinci$i" ] || die "missing /dev/davinci$i (need 8x Ascend 910B)"; done
[ -d "$MODEL_HOST" ] || die "model dir not found: $MODEL_HOST"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "docker image not found: $IMAGE (load/pull it first: se docs)"
# MTP head version check (critical: old MTP head => AL ~2.7 vs ~3.9, code/chat -28%/-17%)
SHARD20="$MODEL_HOST/quant_model_weights-00020-of-00020.safetensors"
if [ -f "$SHARD20" ] && command -v md5sum >/dev/null; then
  s20md5="$(md5sum "$SHARD20" | awk '{print $1}')"
  if [ "$s20md5" != "a58fa4744df41e612701ab38c66a9189" ]; then
    say "WARN: MTP head shard20 md5=$s20md5 (expected a58fa4744df41e612701ab38c66a9189 = 12-07 new MTP head)."
    say "      Old MTP head gives AL ~2.7 (new ~3.9): code/chat will be ~28%/17% slower. See README 1.3."
  else
    say "MTP head shard20 md5 OK (new MTP head)"
  fi
fi

# auto-detect IP/NIC
if [ -z "$NIC" ]; then
  NIC="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
  [ -n "$NIC" ] || NIC="$(ip -4 -o addr show scope global 2>/dev/null | awk 'NR==1{split($2,a,"@"); print a[1]}')"
fi
if [ -z "$IP" ]; then
  IP="$(ip -4 -o addr show dev "$NIC" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)"
fi
[ -n "$IP" ] && [ -n "$NIC" ] || die "cannot auto-detect IP/NIC; pass --ip/--nic"
say "mode=$MODE image=$IMAGE container=$NAME ip=$IP nic=$NIC port=$PORT deploy_dir=$DEPLOY_DIR"

# ---- 1. prepare deploy dir -------------------------------------------------
say "prepare deploy dir $DEPLOY_DIR"
mkdir -p "$DEPLOY_DIR/cache" "$DEPLOY_DIR/lib"
[ -d "$DEPLOY_DIR/cache/vllm" ] || mkdir -p "$DEPLOY_DIR/cache/vllm"

cp -f "$SELF_DIR/configs/capacity/start.sh" "$DEPLOY_DIR/start.sh"
cp -f "$SELF_DIR/configs/capacity/run_container.sh" "$DEPLOY_DIR/run_container.sh"
cp -f "$SELF_DIR/patches/"*.py "$DEPLOY_DIR/"
# opt2 assets (AscendC custom-op .so + wrappers; used by patches in §3.6)
for a in gdn_recurr_custom gdn_norm_custom gdn_conv_custom hc_catlass rg_shared_custom; do
  [ -d "$SELF_DIR/assets/$a" ] && cp -a "$SELF_DIR/assets/$a" "$DEPLOY_DIR/" 2>/dev/null || true
done
cp -f "$SELF_DIR/scripts/"*.py "$DEPLOY_DIR/" 2>/dev/null || true
cp -f "$SELF_DIR/scripts/"*.sh "$DEPLOY_DIR/" 2>/dev/null || true
cp -f "$SELF_DIR/configs/capacity/model.env.example" "$DEPLOY_DIR/model.env"

# replace placeholders in the copied config
sed -i -e "s/^LOCAL_IP=.*/LOCAL_IP=$IP/" \
       -e "s/^NIC_NAME=.*/NIC_NAME=$NIC/" \
       -e "s/^PORT=.*/PORT=$PORT/" \
       -e "s|^MODEL_PATH=.*|MODEL_PATH=/workspace/Qwen4-35B-A3B-w8a8-mtp|" \
       "$DEPLOY_DIR/model.env"
sed -i -e "s/192\.0\.2\.[0-9]\+/$IP/g" \
       -e "s/NIC_NAME=\"\${NIC_NAME:-eth0}\"/NIC_NAME=\"\${NIC_NAME:-$NIC}\"/" \
       "$DEPLOY_DIR/start.sh"
sed -i -e "s|/data/models/Qwen4-35B-A3B-w8a8-mtp|$MODEL_HOST|g" "$DEPLOY_DIR/run_container.sh"
if [ "$MODE" = "capacity" ]; then
  sed -i -e "s/^export QWEN4_QSA_DVA_GB=.*/export QWEN4_QSA_DVA_GB=$DVA_GB/" \
         -e "s/^export QWEN4_QSA_DVA_HBM_BLOCKS=.*/export QWEN4_QSA_DVA_HBM_BLOCKS=$HBM_BLOCKS/" \
         -e "s/^export QWEN4_QSA_KV_MODE=.*/export QWEN4_QSA_KV_MODE=$KV_MODE/" \
         -e "s/^export QWEN4_QSA_DVA_GDN_BLOCKS=.*/export QWEN4_QSA_DVA_GDN_BLOCKS=$GDN_BLOCKS/" \
         -e "s/^export QWEN4_QSA_DVA_PLE_BLOCKS=.*/export QWEN4_QSA_DVA_PLE_BLOCKS=$PLE_BLOCKS/" \
         "$DEPLOY_DIR/start.sh"
fi
chmod +x "$DEPLOY_DIR/run_container.sh" "$DEPLOY_DIR/start.sh" "$DEPLOY_DIR/apply_"*.py 2>/dev/null || true
[ -f "$DEPLOY_DIR/apply_p1b_v034.py" ] || say "WARN: apply_p1b_v034.py not in deploy dir (patch list from upstream)"

# ---- 2. capacity: hugepages + QSA checks ----------------------------------
if [ "$MODE" = "capacity" ]; then
  [ -n "$QSA_SRC" ] || die "--mode capacity requires --qsa-src DIR (qwen4-ascend-dva-kv checkout)"
  [ -f "$QSA_SRC/qsa_dva_plugin.py" ] || die "bad --qsa-src: $QSA_SRC (no qsa_dva_plugin.py)"
  [ -f "$QSA_SRC/scripts/apply_qwen4_opt_patches.py" ] || die "bad --qsa-src: missing scripts/apply_qwen4_opt_patches.py"
  if [ "$SKIP_HUGEPAGES" = "0" ]; then
    pages=$(( (DVA_GB * 8 + 2) * 512 ))
    say "set vm.nr_hugepages=$pages (DVA_GB=$DVA_GB x 8 ranks + 2GiB margin; 2MB pages)"
    sysctl -w "vm.nr_hugepages=$pages" >/dev/null
    echo "vm.nr_hugepages = $pages" > /etc/sysctl.d/99-qsa-dva-hugepages.conf
    grep -E 'HugePages_Total|HugePages_Free' /proc/meminfo || true
  fi
fi

# ---- 3. (re)start container ------------------------------------------------
wait_health() {
  local timeout="$1"; local t=0
  while [ "$t" -lt "$timeout" ]; do
    code="$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)"
    if [ "$code" = "200" ]; then echo; say "health 200 after ${t}s"; return 0; fi
    sleep 15; t=$((t+15))
    if [ $((t % 60)) -eq 0 ]; then echo -n "."; fi
  done
  echo; return 1
}

if docker container inspect "$NAME" >/dev/null 2>&1; then
  if [ "$RECREATE" = "1" ]; then
    say "recreating container $NAME (--recreate)"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    IMAGE="$IMAGE" NAME="$NAME" bash "$DEPLOY_DIR/run_container.sh"
  else
    say "reusing existing container $NAME via docker restart"
    docker restart "$NAME" >/dev/null
  fi
else
  IMAGE="$IMAGE" NAME="$NAME" bash "$DEPLOY_DIR/run_container.sh"
fi
say "waiting health (first boot compiles custom ops; up to 1800s)..."
wait_health 1800 || die "health timeout; check: docker logs $NAME"

# ---- 4. capacity: install DVA inside the container (one-time) -------------
if [ "$MODE" = "capacity" ]; then
  if docker exec "$NAME" bash -lc 'test -f /opt/qsa_dva/qsa_dva_plugin.py && grep -q qsa_dva_plugin /vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/__init__.py' 2>/dev/null; then
    say "DVA already installed in container (skipping re-install)"
  else
    say "install DVA: docker cp -> build kernels -> patches (C3->DVA->C3) -> hooks/shim"
    docker exec "$NAME" bash -lc 'rm -rf /opt/qsa_dva && mkdir -p /opt/qsa_dva'
    docker cp "$QSA_SRC/." "$NAME:/opt/qsa_dva"
    if [ "$SKIP_BUILD" = "0" ]; then
      docker exec "$NAME" bash -lc 'cd /opt/qsa_dva && bash scripts/build_kernels.sh ascend910b4'
    else
      say "skip build_kernels (using prebuilt)"
    fi
    # apply the upstream 15 source patches with our C3-ordering wrapper (reverts C3 -> DVA -> re-applies C3)
    docker exec -e "Q4_WS=/vllm-workspace" \
      -e "Q4_C3_SCRIPT=/workspace/deploy/apply_c3_mtp_hidden_copy.py" \
      -e "DVA_PATCH_SCRIPT=/opt/qsa_dva/scripts/apply_qwen4_opt_patches.py" \
      "$NAME" bash -lc 'python3 /workspace/deploy/apply_dflash2_phase1.py --ops all --patch-script /opt/qsa_dva/scripts/apply_qwen4_opt_patches.py --apply'
    # hooks + memfabric shim (skip framework patches: already applied above)
    docker exec -e "QWEN4_QSA_SKIP_FRAMEWORK_PATCHES=1" \
      "$NAME" bash -lc 'python3 /opt/qsa_dva/scripts/install_hooks.py'
    say "clear torch_compile_cache and restart (MUST restart, not recreate)"
    docker exec "$NAME" bash -lc 'rm -rf /root/.cache/vllm/torch_compile_cache' || true
    docker restart "$NAME" >/dev/null
    say "waiting health after DVA restart (up to 1800s)..."
    wait_health 1800 || die "health timeout after DVA restart; check: docker logs $NAME"
  fi
fi

# ---- 5. verify -------------------------------------------------------------
say "verify metrics"
METRICS="$(curl -s -m 5 "http://127.0.0.1:$PORT/metrics" || true)"
echo "$METRICS" | grep -oE 'kv_cache_size_tokens="[0-9]+"' | head -1 || true
echo "$METRICS" | grep -oE 'kv_cache_max_concurrency="[0-9.]+"' | head -1 || true
echo "$METRICS" | grep -oE 'num_gpu_blocks="[0-9]+"' | head -1 || true
echo "$METRICS" | grep -oE 'mamba_ssm_cache_dtype="[a-z0-9]+"' | head -1 || true
grep -E 'HugePages_Total|HugePages_Free' /proc/meminfo || true
docker logs "$NAME" 2>&1 | grep -E 'Tiered v[12].*blocks|offload_init|NPU KV cache size' | tail -3 || true
say "capacity mode expected: kv_cache_size_tokens=5639008 (DVA17) / blocks 7502; plus native KV offload tier (config_info cpu_num_chunks/cpu_kv_cache_size_tokens)"

if [ "$DO_SMOKE" = "1" ]; then
  say "run smoke_test.py"
  python3 "$DEPLOY_DIR/smoke_test.py" "http://127.0.0.1:$PORT" || say "smoke failed (see output above)"
fi

cat <<EOF

[deploy] DONE (mode=$MODE, container=$NAME, port=$PORT)
  health   : http://127.0.0.1:$PORT/health
  metrics  : http://127.0.0.1:$PORT/metrics
  logs     : docker logs $NAME
  bench    : python3 $DEPLOY_DIR/bench.py http://127.0.0.1:$PORT
  gsm8k    : python3 $DEPLOY_DIR/gsm8k_smoke.py --n 50
  rollback : (capacity) docker exec $NAME python3 /workspace/deploy/apply_dflash2_phase1.py --ops all --revert ; docker restart $NAME
EOF
