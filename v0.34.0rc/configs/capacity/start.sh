#!/usr/bin/env bash
# Qwen4-35B-A3B W8A8 (ModelSlim) on 8x910B4 / vllm-ascend v0.34.0rc1 — capacity (opt2 final stack)
# 服务化参数参考 104（/data/qwen4-deploy/model.env + start.sh）；未套用 104 的 v0.32 时代 hotpatch/jemalloc
set -eo pipefail
DEPLOY_DIR=/workspace/deploy
[ -f "$DEPLOY_DIR/model.env" ] && source "$DEPLOY_DIR/model.env"

MODEL_PATH="${MODEL_PATH:-/workspace/Qwen4-35B-A3B-w8a8-mtp}"
LOCAL_IP="${LOCAL_IP:-192.0.2.11}"
NIC_NAME="${NIC_NAME:-eth0}"
PORT="${PORT:-8088}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b-w8a8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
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
export VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT=300
if [ -f /workspace/deploy/lib/libjemalloc.so.2 ]; then
  export LD_PRELOAD="/workspace/deploy/lib/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
  echo "[start.sh] jemalloc LD_PRELOAD=$LD_PRELOAD"
fi

echo "[start.sh capacity] MODEL_PATH=$MODEL_PATH PORT=$PORT LEN=$MAX_MODEL_LEN SEQS=$MAX_NUM_SEQS UTIL=$GPU_MEM_UTIL BLOCK=$BLOCK_SIZE NIC=$NIC_NAME"
python3 -c "import json;d=json.load(open('$MODEL_PATH/config.json'));print('[start.sh] arch',d['architectures'],d['model_type'],'text',d['text_config']['model_type'])"
ls "$MODEL_PATH"/quant_model_description.json >/dev/null && echo "[start.sh] ModelSlim signature present"

python3 /workspace/deploy/apply_p1b_v034.py --apply 2>/dev/null || echo "[hotpatch] p1b skipped"
python3 /workspace/deploy/apply_q4_no_fill.py --apply 2>/dev/null || echo "[q4-qsa-nofill] skipped"
python3 /workspace/deploy/apply_c3_mtp_hidden_copy.py --apply 2>/dev/null || echo "[c3] skipped"
python3 /workspace/deploy/apply_c4_routing_cumsum.py --apply 2>/dev/null || echo "[c4a] skipped"
python3 /workspace/deploy/apply_fast_expert_mask.py --apply 2>/dev/null || echo "[c5] skipped"
python3 /workspace/deploy/apply_c5b_mask_triton.py --apply 2>/dev/null || echo "[c5b] skipped"
python3 /workspace/deploy/apply_hc_no_textgr.py --apply 2>/dev/null || echo "[hc-notg] skipped"
python3 /workspace/deploy/apply_hc_gatemix_bs.py --apply 2>/dev/null || echo "[hc-gmix-bs] skipped"
python3 /workspace/deploy/apply_hc_catlass.py --apply 2>/dev/null || echo "[hc-catlass] skipped"
python3 /workspace/deploy/apply_prep_lazy.py --apply 2>/dev/null || echo "[prep-lazy] skipped"
python3 /workspace/deploy/apply_prep_quickcache.py --apply 2>/dev/null || echo "[prep-qc] skipped"
python3 /workspace/deploy/apply_ngram_fast.py --apply 2>/dev/null || echo "[ngram-fast] skipped"
python3 /workspace/deploy/apply_gdn_meta_cache.py --apply 2>/dev/null || echo "[gdn-mc] skipped"
python3 /workspace/deploy/apply_gbsa_count_fast.py --apply 2>/dev/null || echo "[gbsa-cnt] skipped"
python3 /workspace/deploy/apply_q4_li_meta_zero.py --apply 2>/dev/null || echo "[li-meta-zero] skipped"
python3 /workspace/deploy/apply_q4_gbsa_meta_tpl.py --apply 2>/dev/null || echo "[gbsa-meta-tpl] skipped"
python3 /workspace/deploy/apply_q4_gbsa_meta_tpl_fast.py --apply 2>/dev/null || echo "[gbsa-meta-tpl-fast] skipped"
python3 /workspace/deploy/apply_q4_qsa_compress_fast.py --apply 2>/dev/null || echo "[qsa-compress-fast] skipped"
python3 /workspace/deploy/apply_q4_gbsa_meta_lut.py --apply 2>/dev/null || echo "[gbsa-meta-lut] skipped"
python3 /workspace/deploy/apply_q4_dva_dense_attn.py --apply 2>/dev/null || echo "[q4-dva-dense-attn] skipped"
python3 /workspace/deploy/apply_q4_dva_union_hoist.py --apply 2>/dev/null || echo "[q4-dva-union-hoist] skipped"
python3 /workspace/deploy/apply_kvoff_c_plugin.py --apply 2>/dev/null || echo "[kvoff-c-plugin] skipped"
python3 /workspace/deploy/apply_kvoff_c_connector.py --apply 2>/dev/null || echo "[kvoff-c-connector] skipped"
python3 /workspace/deploy/apply_kvoff_c_config.py --apply 2>/dev/null || echo "[kvoff-c-config] skipped"
python3 /workspace/deploy/apply_kvoff_c_scheduler.py --apply 2>/dev/null || echo "[kvoff-c-scheduler] skipped"
python3 /workspace/deploy/apply_kvoff_c_fastpath.py --apply 2>/dev/null || echo "[kvoff-c-fastpath-a1] skipped"
python3 /workspace/deploy/apply_kvoff_c_fastpath2.py --apply 2>/dev/null || echo "[kvoff-c-fastpath-a23] skipped"
python3 /workspace/deploy/apply_gdn_merged_proj.py --apply 2>/dev/null || echo "[gdn-merged-proj] skipped"
python3 /workspace/deploy/apply_npug_capture_limit.py --apply 2>/dev/null || echo "[npug-cap] skipped"
python3 /workspace/deploy/apply_q4_shared_fused.py --apply 2>/dev/null || echo "[q4-shared-fused] skipped"
python3 /workspace/deploy/apply_q4_moe_router_gateup.py --apply 2>/dev/null || echo "[q4-router-gateup] skipped"
python3 /workspace/deploy/apply_q4_rg_shared_catlass.py --apply 2>/dev/null || echo "[q4-rg-shared-catlass] skipped"
python3 /workspace/deploy/apply_draft_lmhead_wo8.py --apply 2>/dev/null || echo "[draft-lmhead-wo8] skipped"
python3 /workspace/deploy/apply_greedy_argmax_npu.py --apply 2>/dev/null || echo "[greedy-argmax-npu] skipped"
python3 /workspace/deploy/apply_greedy_finalize.py --apply 2>/dev/null || echo "[greedy-finalize] skipped"
python3 /workspace/deploy/apply_fused_vocab_embed.py --apply 2>/dev/null || echo "[fused-vocab-embed] skipped"
python3 /workspace/deploy/apply_fused_ag_layout.py --apply 2>/dev/null || echo "[fused-ag-layout] skipped"
python3 /workspace/deploy/apply_ple_conv_wtap_cache.py --apply 2>/dev/null || echo "[ple-wtap-cache] skipped"
python3 /workspace/deploy/apply_q4_gdn_recurr_custom.py --apply 2>/dev/null || echo "[q4-gdn-recurr] skipped"
python3 /workspace/deploy/apply_q4_gdn_norm_custom.py --apply 2>/dev/null || echo "[q4-gdn-norm] skipped"
export Q4_FAST_EXPERT_MASK=2
export Q4_HC_TEXTGR=0
export Q4_FAST_NGRAM=1
export Q4_GDN_META_CACHE=1
export Q4_FAST_GBSA_CNT=1
export Q4_GDN_MERGED_PROJ=1
export Q4_QSA_GBSA_META_TPL=1
# Round-7 S9: fast compress kernel regresses c8 prefill at large rows (352/704 tokens) -> disable via env=0
# (the patch apply_q4_qsa_compress_fast.py stays; env=0 routes to the original kernel; c8 +10-11%, c1 neutral)
export Q4_QSA_COMPRESS_FAST=0
export Q4_QSA_LI_META_ZERO=1
export Q4_QSA_GBSA_META_LUT=1
export Q4_QSA_NO_FILL=1
export Q4_QSA_DVA_DENSE_ATTN=1
export Q4_MOE_SHARED_FUSED=1
export Q4_MOE_ROUTER_GATEUP=1
export Q4_GDN_RECURR_CUSTOM=1
export Q4_GDN_NORM_CUSTOM=1
export Q4_DRAFT_LMHEAD_WO8=1
export Q4_GREEDY_ARGMAX_NPU=1
export Q4_PLE_WTAP_CACHE=1
export Q4_FUSED_VOCAB_EMBED=1
export Q4_GREEDY_FINALIZE=1
export Q4_FUSED_AG_LAYOUT=1
export Q4_RG_SHARED_CATLASS=1
# [dvakv phase2a] QSA Tiered DVA pure-HBM compressed KV (KV_MODE=1 INT8_G32; DVA_GB=0)
export QWEN4_QSA_DVA_OFFLOAD=1
export QWEN4_QSA_DVA_GB=17
export QWEN4_QSA_DVA_HBM_BLOCKS=800
export QWEN4_QSA_KV_MODE=6
export QWEN4_QSA_DVA_SCRATCH_ROWS=256
export QWEN4_QSA_DVA_SCRATCH_MB=640
export QWEN4_QSA_DVA_GDN_BLOCKS=864
export QWEN4_QSA_DVA_PLE_BLOCKS=512
export QWEN4_QSA_DVA_DRAFT_BLOCKS=1536
export QWEN4_QSA_DVA_SOC=ascend910b4
python3 /workspace/deploy/apply_q4_mc2_mask_fast.py --apply 2>/dev/null || echo "[q4-mc2-mask-fast] skipped"
python3 /workspace/deploy/apply_q4_gdn_pad_fast.py --apply 2>/dev/null || echo "[q4-gdn-pad-fast] skipped"
python3 /workspace/deploy/apply_q4_gdn_conv_ascendc.py --apply 2>/dev/null || echo "[q4-gdn-conv] skipped"
export Q4_MC2_MASK_FAST=1
export Q4_GDN_PAD_FAST=1
export Q4_GDN_CONV_ASCENDC=1
exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}" --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --block-size "$BLOCK_SIZE" \
  --mamba-ssm-cache-dtype bfloat16 \
  --kv-offloading-size 256 \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_prefill_cudagraph_capture_tokens":4096}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_super_kernel":false,"enable_static_kernel":false}}' \
  ${EXTRA_ARGS}
