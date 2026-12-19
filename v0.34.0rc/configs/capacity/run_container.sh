#!/usr/bin/env bash
# Qwen4-35B-A3B W8A8 service on capacity node — vllm-ascend v0.34.0rc1
set -euo pipefail
IMAGE="${IMAGE:-quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1-openeuler}"
NAME="${NAME:-qwen4-35b-a3b-w8a8}"
docker rm -f "$NAME" 2>/dev/null || true
DEVICES=()
for i in 0 1 2 3 4 5 6 7; do DEVICES+=(--device "/dev/davinci$i"); done
docker run -d --name "$NAME" \
  --privileged \
  --net=host --ipc=shareable --shm-size=128g \
  "${DEVICES[@]}" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v /data/qwen4-034-deploy/cache:/root/.cache \
  -v /data/qwen4-034-deploy/skcache:/workspace/static_kernel_compile_outputs \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /data/models/Qwen4-35B-A3B-w8a8-mtp:/workspace/Qwen4-35B-A3B-w8a8-mtp \
  -v /data/models/Qwen4-35B-A3B-Dflash2:/workspace/Qwen4-Dflash2 \
  -v /data/qwen4-034-deploy:/workspace/deploy \
  --entrypoint bash "$IMAGE" /workspace/deploy/start.sh
