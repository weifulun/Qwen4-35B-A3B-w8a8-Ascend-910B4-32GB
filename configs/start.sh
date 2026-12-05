#!/usr/bin/env bash
# Qwen4-35B-A3B W8A8 (ModelSlim) on 8x910B4 / vllm-ascend v0.32.0rc1-pgo
set -eo pipefail
DEPLOY_DIR=/workspace/deploy
[ -f "$DEPLOY_DIR/model.env" ] && source "$DEPLOY_DIR/model.env"

MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen4-35B-A3B-w8a8-mtp}"
LOCAL_IP="${LOCAL_IP:-<NODE_IP>}"
NIC_NAME="${NIC_NAME:-eth0}"
PORT="${PORT:-8080}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b-w8a8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
BLOCK_SIZE="${BLOCK_SIZE:-768}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

set +u
[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
IR_ENV=$(ls -1 /usr/local/Ascend/cann-*/share/info/ascendnpu-ir/bin/set_env.sh 2>/dev/null | head -1 || true)
[ -n "${IR_ENV:-}" ] && source "$IR_ENV"
[ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
set -u

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME" HCCL_SOCKET_IFNAME="$NIC_NAME"
export HCCL_BUFFSIZE=4096 HCCL_CONNECT_TIMEOUT=1200
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1
export Q4_ALLOW_DFLASH="1"
export Q4_MAX_CONCURRENT_BATCHES="0"
export VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT=300
export VLLM_TORCH_PROFILER_DIR=/workspace/deploy/prof

echo "[start.sh/w8a8] MODEL_PATH=$MODEL_PATH PORT=$PORT LEN=$MAX_MODEL_LEN SEQS=$MAX_NUM_SEQS UTIL=$GPU_MEM_UTIL BLOCK=$BLOCK_SIZE NIC=$NIC_NAME"
python3 -c "import json;d=json.load(open('$MODEL_PATH/config.json'));print('[start.sh] arch',d['architectures'],d['model_type'],'text',d['text_config']['model_type'])"
ls "$MODEL_PATH"/quant_model_description.json >/dev/null && echo "[start.sh] ModelSlim signature present"

# --- hotpatches (idempotent, replayed every boot) ---
python3 /workspace/deploy/patches/sched_nct/apply_sched_nct.py --apply 2>/dev/null || echo "[hotpatch] snct apply skipped"
python3 /workspace/deploy/patches/moe_tail_add/apply_moe_tail_add.py --apply 2>/dev/null || echo "[hotpatch] mta apply skipped"
python3 /workspace/deploy/patches/apply_argmax_patch.py 2>/dev/null || echo "[hotpatch] argmax apply skipped"
python3 /workspace/deploy/patches/apply_p1b_qsa_meta.py 2>/dev/null || echo "[hotpatch] p1b apply skipped"
python3 /workspace/deploy/patches/apply_q4_allow_dflash.py 2>/dev/null || echo "[patch] dflash-allow skipped"
python3 /workspace/deploy/patches/apply_q4_batchdepth2.py 2>/dev/null || echo "[patch] q4depth2 skipped"
# --- jemalloc (gate: FN_JEMALLOC=1, default on) ---
if [ "${FN_JEMALLOC:-1}" = "1" ] && [ -f /workspace/deploy/lib/libjemalloc.so.2 ]; then
  export LD_PRELOAD="/workspace/deploy/lib/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
  echo "[start.sh] jemalloc LD_PRELOAD=$LD_PRELOAD"
fi

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}" --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --block-size "$BLOCK_SIZE" \
  --enable-prefix-caching --mamba-cache-mode align --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":1,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_super_kernel":true,"enable_static_kernel":true}}' \
  ${EXTRA_ARGS}
