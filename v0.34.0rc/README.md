# Qwen4-35B-A3B (W8A8) on 8×Ascend 910B4 — vllm-ascend **v0.34.0rc1** 容量态复现指南（DVA17 + native KV offload）

## 0. 结果速览（实测）

硬件：单机 8×Ascend 910B4 32GB（A2），TP8 + EP8，W8A8 + MTP spec5，`MAX_MODEL_LEN=1048576`、`MAX_NUM_SEQS=32`、`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88`。

| 指标 | **容量态（DVA17/mode6 + native KV offload 256）** |
|---|---:|
| **KV 容量（tokens / @1M 并发）** | **5,639,008 / 5.378×**（+ CPU offload tier **4,730 / 3,620,266**〔Round-9 K1-384+S1；pinned 48 GiB/rank〕→ 前缀内容容量 **9,259,274 / ≈8.83×**，+15% vs R8；109 S9 8,052,263） |
| KV blocks | 7,502（L1 800 + L2 6,702） |
| HBM KV 占用/卡 | 11.67 GiB（L1 6.45 + r4/r5 + GDN） |
| 单流 bench（512 tok，temp0，thinking off） | essay **112–125** / code **~230**（109 TP2+compress；bench 234.8 pair）/ **221–222**（110 TP2 终态） / chat **160–180** tok/s |
| 并发 aggregate（c1 / c8 / c16 / c32） | **171 / 743 / 1,169 / 1,830** tok/s（109 终态验收） |
| 投机接受长度 AL / step | **3.86–3.90 / 16.78–17.16 ms**（MTP5）；TTFT44 warm **132 ms（109）/ 142 ms（110）** |
| GSM8K（50 题） / GSM8K-100 | **50/50**；GSM8K-100 97–100/100 |
| GPQA-Diamond（198，thinking on，**不设 token 预算**，c8，temp0） | all-198 81.8%（162/198，12 个超时）；**answered-only 87.1%（162/186）** |
| 长上下文 needle | 131K 10.4s / 262K 18.2–22.7s / **920K PASS（L2 内 needle@0.9）** / **4×161K PASS** |
| 极限压测 | **2×920K PASS**（1.84M active tok，553s）；**32×131K PASS**（3.93M active tok ≈3.75×1M，314s） |
| c8 soak | 30min 768/768 ok（432.8 tok/s） |
| prefill TTFT（稳态） | 44 0.132–0.142（round-4 T3 后 warm）/ 359 0.66 / 2728 1.36–1.65 / 29961 2.92 s（≤4K 慢 4–6×） |

> **容量态历史**：第一版 95.0/180.8/138.9 tok/s、c1/c8/c16/c32 = 140.4/665.0/1,090.9/1,689.3、step 19.55/19.68ms；
> 第二轮（§3.6）：step 21.23/21.07 → 17.51/17.73–17.76 ms；**第三轮（§3.7）**：109 step 16.78、code bench 234.9 tok/s（错峰口径）、110 step 17.15、code 227.9；
> **第四轮（§3.8）**：保留 DVA17 + vLLM 原生 KV offload（L1-only）→ reload 一致、`external_prefix_cache_hits` 1536/req；
> **第五轮（§3.9）**：`--kv-offloading-size 256`（32 GiB/rank）+ connector fastpath（A1/A2/A3）→ clean warm acc 17.25/17.45 ≈ base、decode-step 16.93；前缀内容容量 **7,537,925 tokens（≈7.19×@1M，+33.7%）**。
> **第六轮（§3.10）**：109 S9（`Q4_QSA_COMPRESS_FAST=0`）修 c8 prefill（0.565→0.19 s/req）→ **c8 969.1（+10–11%，C8 Base 963 达标）**；code-only×8 234.2；HC int8/W8A8-GDN/D1 CANN/LIv2 等否证或 headroom。
> **第七轮（§3.11/§3.12，Round-8）**：110 **F3-v3**（GDN 别名去重；`F3V3=1`/config `c3386020`；start `2bb4901f`）→ cpu tier **3,153 / 2,413,255 / 274,824,560,640**（pinned 31.994 GiB/rank）→ **总 8,052,263 tokens（7.68×@1M，+42.8%）**；KV 5,639,008/7502 不变；109 S9 终态 `66c1c279`；Round-8 否证/headroom（A1+A2/A4/#26204 pair/#22538/lean v2/rows-gate/batch32k/HC v4-v5/LIv2/D1 CANN）见 §3.12。

---

## 关于本指南

> 本目录给出在 `vllm-ascend v0.34.0rc1`（vLLM 0.34.0）上、单机 8×910B4 32GB（TP8 + EP8）拉起
> `Qwen4-35B-A3B` W8A8（ModelSlim，含 MTP 头）服务的**容量态**部署：
>
> - **QSA DVA 分层 KV**（L1 HBM BF16 热层 + L2 Host DRAM WHT-4bit 压缩层）：KV 容量 5.38×1M、32×131K 并发；
> - **vLLM 原生 KV offload**（`--kv-offloading-size 256` = 32 GiB/rank，L1-only）：前缀内容容量 7.54M tokens、reload 一致；
> - 前三轮算子级优化 + connector fastpath。
>
> 所有命令/参数/数字均为 8×910B4 真机实测。`<NODE_IP>` 等为占位符，请按本机实际替换。
> **脱敏说明**：本文档及随附文件中的 IP（如 `192.0.2.10`）、网卡名（`eth0`）、主机名为 RFC 5737/示例占位符，**非任何真实环境地址**。

---

## 0.5 一键部署脚本（`deploy.sh`）

本目录提供**一键部署脚本** [`deploy.sh`](deploy.sh)（在宿主以 root 运行；需 docker + 8×`/dev/davinci*`）：

```bash
# 容量态：先准备上游 DVA 仓库，再一键起（会设 hugepages、起容器、装 DVA、清 cache、重启、校验）
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git
git -C qwen4-ascend-dva-kv checkout 1df3094b6993
bash deploy.sh --mode capacity --qsa-src ./qwen4-ascend-dva-kv --ip <HOST_IP> --nic <NIC>
```
> 速度态（speed）已下架：仓库只保留容量态（DVA17 + native KV offload）。`deploy.sh --mode speed` 会直接退出。

它做的事（与 §2/§3 手工步骤等价）：
1. 把 `configs/capacity/` + `patches/*.py` + `scripts/*.py` 拷到 `--deploy-dir`（默认 `/data/qwen4-034-deploy`），并替换 `LOCAL_IP`/`NIC_NAME`/`PORT`；
2. 容量态：按 `--dva-gb` 设 `vm.nr_hugepages`（17 → 70656；8 → 33792）并持久化；校验 `--qsa-src`；
3. 起容器（`run_container.sh`；已有容器则 `docker restart`），**等待 health 200**（首次启动编译 custom ops，可达 10–15 分钟）；
4. 容量态：`docker cp` 上游仓库 → `/opt/qsa_dva` → `build_kernels.sh ascend910b4` → `apply_dflash2_phase1.py --ops all`（C3→DVA→C3）→ `install_hooks.py`（`QWEN4_QSA_SKIP_FRAMEWORK_PATCHES=1`，装 hooks+shim）→ 清 `torch_compile_cache` → `docker restart`（**不重建容器**）→ 再等 health；
5. 打印 metrics 校验（`kv_cache_size_tokens` / `kv_cache_max_concurrency` / `num_gpu_blocks` / `mamba_ssm_cache_dtype`）；`--do-smoke` 可加跑 smoke。

常用选项：`--image`（默认 `quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler-pgo`）、`--model-host`、`--deploy-dir`、`--name`、`--port`、`--dva-gb`、`--hbm-blocks`、`--kv-mode`、`--skip-hugepages`、`--skip-build`、`--recreate`（会删容器——容量态下会丢失容器内 DVA 安装，慎用）。`bash deploy.sh --help` 看全部。

> 注意：容量态安装 DVA 是**容器内**操作（`/opt/qsa_dva`、hooks、shim、源补丁都在容器的可写层）→ 之后一律用 `docker restart`，**不要 `docker rm`/重建容器**（否则需重装 DVA）。`--recreate` 仅用于重来（会清掉 DVA 安装）。

---

## 1. 前置条件

### 1.1 硬件 / 宿主
- 单机 **8× Ascend 910B4 32GB**（A2；910B1–B4 家族兼容），SSH root 或等价权限（`docker`、`sysctl`）。
- CPU 192 核、内存 ≥256 GiB（**容量态需 ≥150 GiB 可用大页**，见 §3.4）、磁盘 ≥100 GiB（镜像约 24 GB + 权重 76 GB）。
- 两模式**各需一台机器**（本指南记为「速度节点」「容量节点」）；同一台机也可先后切换，但不推荐并发混跑。

### 1.2 软件镜像
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`（国内可用镜像如 `quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1-openeuler`，内容相同）。
  - 内含：openEuler 24.03 SP4（glibc 2.38）、Python 3.12.13、torch 2.10.0、torch_npu 2.10.0.post7、vLLM 0.34.0、vllm-ascend 0.34.0rc1、CANN 9.3.0.P257。
- 驱动/固件（HDK）：实测使用 HDK **26.2.RC1**（driver 26.2.rc1 / firmware 9.2.0.2.200）。110 独立复现时从 25.5.1/7.8.0.6.201 升级到 26.2.RC1 后 warm bench 基本不变（code 130.4→130.9）→ HDK 不是解码慢的主因（见下「MTP 头版本」）；仍建议与实测环境一致。
- **PGO 镜像（推荐）**：把 CPython 3.12.13 用 PGO+LTO 编译后的 `libpython3.12.so.1.0`
  覆盖进基础镜像（见 §2.2），做成 `...:v0.34.0rc1-openeuler-pgo`。实测 step −1.78%、TTFT −39~42%。

### 1.3 模型权重（W8A8）
- `Qwen4-35B-A3B` W8A8（ModelSlim 量化，含 MTP 投机头与 `quant_model_description.json`），目录挂到容器 `/workspace/Qwen4-35B-A3B-w8a8-mtp`。
- 本指南假定 `<MODEL_DIR>` 下存在 `config.json`（`architectures` 含 Qwen4Exp*）、`quant_model_description.json`、20 个权重分片与 MTP 权重。
- **注意**：不要把 `GPU_MEM_UTIL` 调到 0.94 之类；本环境 KV 池在 `util 0.88` 下已接近满（见 §4）。
- **⚠ MTP 头版本（关键！）**：`quant_model_weights-00020-of-00020.safetensors` 必须是 **12-07 更新版新 MTP 头**（md5 `a58fa4744df41e612701ab38c66a9189`，size 2,045,649,840）。若 md5 `5757d6f5…` / size 2,045,649,864 则是旧 MTP 头 → MTP 接受率 AL 掉到 ~2.7（新头 ~3.9），code 单流 130 vs 184、chat 115 vs 142（实测 110 独立复现时踩到：容量 KV/GSM/needle 全部一致，仅 decode 慢）。
  核对命令：`md5sum <model_dir>/quant_model_weights-00020-of-00020.safetensors`。
- **W8A8 权重的量化配方**（msmodelslim 26.1.0 + 自写 Qwen4 adapter）：见 [`quantization/README.md`](quantization/README.md) —— `qwen4_w8a8.yaml`（W8A8_DYNAMIC：act per_token int8 / weight per_channel int8；exclude 12 条：GDN/HC/shared_expert/router/MTP/visual/lm_head/embed/PLE）+ `qwen4_adapter.py` + `merge_missing.py`/`normalize_parts.py`；实测量化 9 分 02 秒，GSM8K 全量 BF16 96.74% vs W8A8 96.66%。

### 1.4 部署目录
```
/data/qwen4-034-deploy/            # 宿主部署目录（= 容器 /workspace/deploy）
├── start.sh                       # 见 configs/capacity/start.sh
├── model.env                      # 见 configs/capacity/model.env.example
├── run_container.sh               # 见 configs/capacity/run_container.sh
├── apply_p1b_v034.py              # 原有 P1b 补丁（每次 boot 重放，恢复 qsa.py/qsa_indexer.py）
├── apply_*.py                     # 本仓库 patches/ 的补丁（第一轮 12 个 §2.3 + 第二轮 opt2 19 个 §3.6.1）
├── gdn_recurr_custom/ gdn_norm_custom/ gdn_conv_custom/ hc_catlass/ rg_shared_custom/   # 第二/三轮 assets/（AscendC .so + wrapper；§3.6.2/§3.7.1）
├── lib/libjemalloc.so.2           # 可选（LD_PRELOAD）
└── cache/                         # 挂到容器 /root/.cache（torch_compile_cache）
```

---

## 2. 基础栈复现（容量态的前置）

### 2.1 拉镜像 / 起容器
```bash
# 1) 加载或拉取镜像
docker pull quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler     # 或用离线镜像 tar

# 2) 准备部署目录（把本目录 configs/capacity/* 与 patches/* 拷入）
mkdir -p /data/qwen4-034-deploy /data/qwen4-034-deploy/cache /data/qwen4-034-deploy/lib
cp configs/capacity/start.sh configs/capacity/run_container.sh /data/qwen4-034-deploy/
cp configs/capacity/model.env.example /data/qwen4-034-deploy/model.env   # 按本机改 MODEL_PATH / LOCAL_IP / NIC_NAME
cp patches/*.py /data/qwen4-034-deploy/
# 3) 启动容器（镜像名可用 IMAGE=... 覆盖；run_container.sh 已含 8 卡设备与挂载）
bash /data/qwen4-034-deploy/run_container.sh
```
- `run_container.sh` 关键点：`--privileged`、`--net=host`、`--shm-size=128g`、8×`/dev/davinci$i`、映射
  `/dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc`、宿主 CANN 驱动/dcmi/npu-smi、权重目录与部署目录、`/data/.../cache:/root/.cache`。

### 2.2 PGO 镜像（可选但推荐）
[PGO 构造](https://github.com/weifulun/Qwen4-35B-A3B-w8a8-Ascend-910B4-32GB)：把 CPython 3.12.13 以
`--enable-shared --enable-optimizations --with-lto`（GCC 11.4 / Ubuntu 22.04 构建）编译出
`libpython3.12.so.1.0`（约 30.4 MB，md5 `33d883bcc7210ea8ca34329f1c2f70f6`），再覆盖进基础镜像：
```bash
docker run -d --name pgo-build --network none <stock-image> sleep 600
docker cp libpython3.12.so.1.0 pgo-build:/usr/local/python3.12.13/lib/libpython3.12.so.1.0
docker exec pgo-build python3 -VV        # 应显示 Oct 31 2026 / GCC 11.4.0
docker commit pgo-build <your-registry>/vllm-ascend:v0.34.0rc1-openeuler-pgo
docker rm -f pgo-build
```
（实现细节：PGO 构建脚本与 A/B 记录见 `patches/` 与仓库历史；也可以用你自己的 PGO 构建，只要 ABI 为 Python 3.12.13、glibc ≤2.38 即可。）
`run_container.sh` 中 `IMAGE=...-pgo bash run_container.sh` 即可切换。

### 2.3 12 个补丁（start.sh 每次 boot 幂等重放；全部可 `--revert`/`--status`）

| 编号 | 脚本 | 作用 | 改动文件 |
|---|---|---|---|
| —（前置） | `apply_p1b_v034.py`（原有） | QSA 元数据补丁（每次 boot 先还原 `qsa.py`/`qsa_indexer.py` 再打，**勿在这两文件上加补丁**） | `qwen4_exp/common/qsa_cache.py` 等 |
| C3 | `apply_c3_mtp_hidden_copy.py` | MTP hidden prefix copy → custom op（消除 2×256MiB TensorMove） | `qwen4_exp/amd/model.py` |
| C4 | `apply_c4_routing_cumsum.py` | MoE routing cumsum 融合（type 0） | `.../token_dispatcher.py` |
| C5 | `apply_fast_expert_mask.py` | expert mask 快路（`Q4_FAST_EXPERT_MASK=2`） | `token_dispatcher.py` |
| C5b | `apply_c5b_mask_triton.py` | mask 比较链 → 单 Triton kernel | `token_dispatcher.py` |
| C6 | `apply_hc_no_textgr.py` | HC 回 Triton 链（绕过慢的 CANN TextGatedResidual；`Q4_HC_TEXTGR=0`） | `hc_fused.py` |
| C7 | `apply_prep_lazy.py` | `prepare_attn` 懒构建 | `input_adapter.py` |
| C7b | `apply_prep_quickcache.py` | `_prepare_gbsa/_prepare_lightning` 签名快缓存 | `input_adapter.py` |
| C9 | `apply_ngram_fast.py` | ngram context 融合 Triton（`Q4_FAST_NGRAM=1`） | `model_state.py` |
| C10 | `apply_gdn_meta_cache.py` | GDN builder identity cache（`Q4_GDN_META_CACHE=1`） | `gdn_attn_builder.py` |
| C15 | `apply_gbsa_count_fast.py` | GBSA miss 链 → 单 Triton + cu_q 缓存（`Q4_FAST_GBSA_CNT=1`） | `input_adapter.py` |
| C17 | `apply_gdn_merged_proj.py` | GDN `in_proj_qkvz`+`in_proj_ba` 合并单 GEMV（bit-exact；每 rank +~170MB；`Q4_GDN_MERGED_PROJ=1`） | `vllm_ascend/attention/gdn.py` |
| C20 | `apply_npug_capture_limit.py` | npugraph_ex `capture_limit` 64→512（防达限后永久 fallback eager；`Q4_NPUG_CAPTURE_LIMIT`） | `compilation/compiler_interface.py` |

- 补丁按 `start.sh` 中的顺序执行（`--apply` 幂等）。`qsa.py`/`qsa_indexer.py` 由 P1b 每次 boot 恢复，
  不要在它们上面叠加补丁。
- 补丁为对本环境镜像内 **vllm 0.34.0 + vllm-ascend 0.34.0rc1** 源文件的幂等改写（`/vllm-workspace/vllm`、`/vllm-workspace/vllm-ascend`）。
  升级版本后 `--status` 会报不匹配，请勿强行套用。

### 2.4 关键启动参数（`start.sh`）
```bash
vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 --port 8088 --served-model-name qwen4-35b-a3b-w8a8 \
  --trust-remote-code --quantization ascend \
  --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
  --max-model-len 1048576 --max-num-seqs 32 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.88 --block-size 768 \
  --mamba-ssm-cache-dtype bfloat16 \
  --kv-offloading-size 256 \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_prefill_cudagraph_capture_tokens":4096}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_super_kernel":false,"enable_static_kernel":false}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false,"draft_sample_method":"greedy"}'
```
要点：
- **C19**：`cudagraph_mode=FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`（prefill 捕获网格 39 sizes ≤4096；≤4096 token prompt 的 prefill TTFT 0.13–0.30s，旧配置 0.29–0.64s）。
  配 **C20**（`capture_limit=512`）避免捕获数达默认 64 后永久 fallback。
- `--mamba-ssm-cache-dtype bfloat16`：GDN SSM 状态 bf16（实测 +2.6~2.9% code / +5.6% chat，AL/GSM8K 无退化）。
- `enable_npugraph_ex=true`、`enable_super_kernel=false`、`enable_static_kernel=false`（static/super 路线均已实测否证，见 §6）。
- 每次改源码/配置后**清 `torch_compile_cache`**（`/data/qwen4-034-deploy/cache/vllm/torch_compile_cache`）再 `docker restart`，否则 `ValueError: too many values to unpack` 等缓存错配。

### 2.5 启动验证
```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8088/health   # 200（首次启动 ~7–10 分钟）
curl -s http://127.0.0.1:8088/metrics | grep -E 'kv_cache_size_tokens|kv_cache_max_concurrency|num_gpu_blocks'
# 期望：kv_cache_size_tokens=5639008、kv_cache_max_concurrency≈5.378、num_gpu_blocks=7502（DVA17；+ offload tier 见 §3.9）
python3 smoke_test.py http://127.0.0.1:8088      # 1+1=2 / 红图→red
python3 gsm8k_smoke.py --n 50                    # 期望 ≥48/50
python3 bench.py http://127.0.0.1:8088           # essay / code / chat 单流
python3 bench_conc.py http://127.0.0.1:8088      # c1/c8/c16/c32
```

---

## 3. 容量态：DVA 分层 KV + vLLM 原生 KV offload

> **外部来源与引用**：容量态依赖 [**ShabbyWhineYear/qwen4-ascend-dva-kv**](https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv)
> （Apache-2.0，pin commit `1df3094b6993***`）的 **DVA 分层 KV** 实现（`qsa_dva_plugin.py`、AscendC kernels、15 个源补丁、shim、hooks）。
> 本项目**不修改、不重新分发**其源码，只按上游方式安装并按 §3.2/§3.3 配置（环境变量 / hugepages）。详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

DVA = **Device Virtual Address**：把 host hugepage 以 2MB 页映射到 NPU 可直接访问的 DVA；QSA_MAIN KV 按 block 分为
**L1 HBM 热层**（BF16 零拷贝）与 **L2 Host DRAM**（WHT-4bit 压缩 3.20×）；indexer raw/compressed、GDN、PLE 仍在 HBM 独立池。
只替换 QSA 的 dispatch 路径（`kv_gather_decode`/`kv_gather_flat` 到 HBM scratch 再 GBSA），因此它能**绕开**「GBSA 要求 KV dtype==query bf16」对压缩 KV 的阻塞。

### 3.1 前置（在基础栈上）
1. 先按 §2 把**基础栈**完整拉起并验证（同镜像/PGO、同 12 补丁、同 C19/C20/ssm-bf16；关键是 12 补丁已 applied）。
2. 从上游（pin commit）安装 DVA：
```bash
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git /tmp/qwen4-ascend-dva-kv
cd /tmp/qwen4-ascend-dva-kv && git checkout 1df3094b6993***
# 拷进容器（容器内 /opt/qsa_dva；目录名可任选，下文都指这里）
docker cp /tmp/qwen4-ascend-dva-kv qwen4-35b-a3b-w8a8:/opt/qsa_dva
docker exec qwen4-35b-a3b-w8a8 bash -lc 'python3 /opt/qsa_dva/scripts/build_kernels.sh ascend910b4'
# 注：upstream 仓库 prebuilt/ 亦带 6 款 910B SoC 的预编译 .so；CANN 在镜像内
```
3. **打上游 15 个源补丁 + 安装 hooks / shim**（**必须在容器里做**；注意与我们的 C3 顺序兼容——上游 patch #1 也改 `qwen4_exp/amd/model.py` 的 `_mtp_hidden_buffer[...].copy_(...)` 行，与我们 C3 同位置 → 先 revert C3 → 打上游 15 补丁 → 再 apply C3；本仓库的 `scripts/apply_dflash2_phase1.py --ops all` 已按此顺序封装）：
```bash
# 1) 上游仓库 -> 容器 /opt/qsa_dva
docker exec qwen4-35b-a3b-w8a8 bash -lc 'rm -rf /opt/qsa_dva && mkdir -p /opt/qsa_dva'
docker cp /tmp/qwen4-ascend-dva-kv/. qwen4-35b-a3b-w8a8:/opt/qsa_dva

# 2) 编译内核（ascend910b4）+ 生成 shim（约 1m20s；upstream prebuilt/ 也有预编译）
docker exec qwen4-35b-a3b-w8a8 bash -lc 'cd /opt/qsa_dva && bash scripts/build_kernels.sh ascend910b4'

# 3) 15 个源补丁（C3 -> DVA -> C3 顺序；wrapper 见 scripts/apply_dflash2_phase1.py）
docker exec \
  -e Q4_WS=/vllm-workspace \
  -e Q4_C3_SCRIPT=/workspace/deploy/apply_c3_mtp_hidden_copy.py \
  -e DVA_PATCH_SCRIPT=/opt/qsa_dva/scripts/apply_qwen4_opt_patches.py \
  qwen4-35b-a3b-w8a8 \
  python3 /workspace/deploy/apply_dflash2_phase1.py --ops all \
    --patch-script /opt/qsa_dva/scripts/apply_qwen4_opt_patches.py --apply

# 4) hooks + memfabric shim（跳过框架补丁：上面已打）
docker exec -e QWEN4_QSA_SKIP_FRAMEWORK_PATCHES=1 qwen4-35b-a3b-w8a8 \
  python3 /opt/qsa_dva/scripts/install_hooks.py

# 5) 清 cache + restart（不要重建容器）
docker exec qwen4-35b-a3b-w8a8 rm -rf /root/.cache/vllm/torch_compile_cache
docker restart qwen4-35b-a3b-w8a8
```
   （校验：`apply_dflash2_phase1.py --status`；hook 文件 `patch/{platform,worker}/__init__.py` 各含 2 处 `qsa_dva_plugin.*`；`libmf_hybm_accoffload.so` 由 0B 变为 ~69,960B；manifest 在 `/vllm-workspace/.q4_dflash2_phase1`。）
4. **宿主 hugepages**（DVA_GB=17/卡 → 8 rank × 17GiB = 136GiB + 2GiB 余量 = 138GiB = **70,656 个 2MB 页**）：
```bash
sysctl -w vm.nr_hugepages=70656
echo 'vm.nr_hugepages = 70656' > /etc/sysctl.d/99-qsa-dva-hugepages.conf   # 重启后自动恢复
grep -E 'HugePages_Total|HugePages_Free' /proc/meminfo                    # Total 70656 / Free ~1024
```
   （低占用档：DVA_GB=8 → `vm.nr_hugepages=33792` = 66GiB。）

### 3.2 关键 env（追加到 `start.sh`，见 `configs/capacity/start.sh`）
```bash
export QWEN4_QSA_DVA_OFFLOAD=1
export QWEN4_QSA_DVA_GB=17            # 每卡 L2 Host DRAM 上限（GiB）；8=低占用备选
export QWEN4_QSA_DVA_HBM_BLOCKS=800   # L1 HBM 热层块数（≈614K tokens BF16）
export QWEN4_QSA_KV_MODE=6            # 6 = HYB_K4V4（L1 BF16 + L2 WHT-4bit 3.20×）
export QWEN4_QSA_DVA_SCRATCH_ROWS=256
export QWEN4_QSA_DVA_SCRATCH_MB=640
export QWEN4_QSA_DVA_GDN_BLOCKS=864   # 无 RecoverSSM 时 32 seqs × 3 groups × 8 align = 768 → 864
export QWEN4_QSA_DVA_PLE_BLOCKS=512
export QWEN4_QSA_DVA_DRAFT_BLOCKS=1536
export QWEN4_QSA_DVA_SOC=ascend910b4
```
> **HBM_BLOCKS 必须按实际可用 KV 显存精确复算**（`Available KV cache memory` / `KV cache size` 日志），
> 不要填 99999：plugin 的 `fixed_hbm` 会按 `req_l1_blocks × l1_per_block` 计算并把可用空间压成 1 block。
> 本机 `GPU_MEM_UTIL=0.88`、`MAX_MODEL_LEN=1M`、`BLOCK_SIZE=768`、`MAX_NUM_SEQS=32` 下可用 17.30GiB，
> 对应 `HBM_BLOCKS=800`（L1）+ `DVA_GB=17` → 7502 blocks。
> 其它：保留 C19 `FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`、C20、`--mamba-ssm-cache-dtype bfloat16`、MTP5、1M、seqs32、block768、prefix caching、engram cpu_offload。

### 3.3 启动与验证
```bash
# 清 torch_compile_cache 后 restart（DVA 首次启动 ~10 分钟）
docker restart qwen4-35b-a3b-w8a8
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8088/health     # 200
curl -s http://127.0.0.1:8088/metrics | grep -E 'kv_cache_size_tokens|kv_cache_max_concurrency|num_gpu_blocks'
# 期望：kv_cache_size_tokens=5639008、kv_cache_max_concurrency≈5.378、num_gpu_blocks=7502、mamba_ssm_cache_dtype=bfloat16
docker logs qwen4-35b-a3b-w8a8 2>&1 | grep -E 'Tiered v2|offload_init|NPU KV cache size' | tail
# 期望：Qwen4 QSA Tiered v2 [HYB_K4V4 L2=3.20x]: 7502 blocks (~5.76M tokens, blk=768) = L1 HBM[800] ... + L2 Host DVA[6702] ...
#       NPU KV cache size: 5,639,008 tokens, Maximum concurrency for 1,048,576 tokens per request: 5.38x
python3 smoke_test.py http://127.0.0.1:8088 ; python3 gsm8k_smoke.py --n 50 ; python3 bench.py http://127.0.0.1:8088
```
（DVA 8GiB 档：`QWEN4_QSA_DVA_GB=8`、`vm.nr_hugepages=33792` → 3,927 blocks / 2,951,797 tokens / 2.815×；其余 env 同。）

### 3.4 关闭 / 回滚
- **DVA off（同安装、不重装）**：`start.sh` 中 `QWEN4_QSA_DVA_OFFLOAD=0` → 插件 strict no-op → KV 回 1,475,523/1.41×（仅基础栈；源补丁保留，非字节级回退）。
- **完全回 v3（基础栈字节级）**：上游 `apply_qwen4_opt_patches.py --ops all --revert`（16 文件）+ 还原 hooks `patch/{platform,worker}/__init__.py`、0 字节 `libmf_hybm_accoffload.so`；恢复 `start.sh`/`model.env` 到基础栈；清 cache restart；
  然后 `sysctl -w vm.nr_hugepages=0` 并删 `/etc/sysctl.d/99-qsa-dva-hugepages.conf` 释放 138GiB。
- 不改配置直接切档/回滚可参考 `scripts/dva_switch.sh`（本仓库提供，按 109 目录结构写；可按实际路径调整）。

### 3.5 容量态代价与注意事项（实测）
- **≤4K prefill 慢 4–6×**（44 0.159s、359 0.66s、2728 1.36–1.65s）；30K 2.92s；
  920K prompt 约 33% KV 在 L2，prefill 吞吐 ~4.3k tok/s（全 L1 524K ~10.5k tok/s）。
- 单流/并发吞吐：第一版容量态 code 180.8 / c32 1,689 → Round-4 code 234.9 / c32 1,830；**短/中 prefill 延迟是主要代价**。
- **DVA plugin 运行期会覆盖** QSA 的 `_dispatch_qsa`/`prepare_positions`/`_persistent_metadata` 等，并绕过我们 C7/C15 在
  `_prepare_gbsa`/positions 内的部分优化（实测影响在噪声级；DVA 收益远大于此）。
- **宿主资源**：hugepages 138 GiB（DVA17）/ 66 GiB（DVA8）；8 rank × 17GiB `memfabric offload` reserve。
- **不要**把外部 KV 池（AscendStoreConnector + memcache_hybrid 1.3.1）叠加到 DVA 容量态上：
  实测于启动即 `pool_worker.py:531 AssertionError: The external block size must be an integer multiple of the kernel block size`
  （DVA `num_blocks=7502` vs QSA L1 4800 / GDN 864 / PLE 512；L2 在 MemFabric host slab，非 device KV tensor）。
  二者共存需定制 DVA-aware connector（未做，见机会点）。
- **HBM 高水位**：C19 >4096 token 的 fallback 处理长 prompt 后 allocator/workspace 高水位可达 32.2/32.8GB（余 ~0.5GB）→ 避免长 prompt 并发冲击；容量态 DVA17 实测余 ~5.6GB。
- **质量**：GSM8K 50/50；needle 131K/262K/524K/920K（0.9 位置在 L2）PASS；4×161K / 2×920K / 32×131K 均 PASS；GPQA answered-only 87.1%（官方 86.9% 参照，噪声内）。

---

## 3.6 第二轮（opt2）算子级优化终态（容量态，2026-12-20）

> 第一轮（2026-12-19）的 12 个补丁 + DVA 分层 KV 见 §2.3 / §3。本节是**第二轮 opt2**（先 host 减负、再算子级 device 优化）的终态，
> 两机实测（109 为主调；110 镜像同栈）。**`configs/capacity/start.sh` 即终态配置**（31 条 apply hook + 对应 exports）。
> 说明：实机 109 的 start.sh 为 29 条 hook —— `apply_hc_gatemix_bs.py` / `apply_hc_catlass.py` / `apply_q4_moe_router_gateup.py`
> 在实机上是早前 apply 一次后持久化在容器写层（不在每次 boot 重放）；仓库版为便于新机复现，把这 3 条也放进 start.sh（均幂等）。

### 3.6.1 新增补丁（19 个，`patches/`；均在 `start.sh` 中按序 `--apply`）

| 编号 | 脚本 | 作用 | env（start.sh 中 export） |
|---|---|---|---|
| G1 | `apply_draft_lmhead_wo8.py` | draft-only lm_head weight-only int8（W8A16；target lm_head 保持 bf16；HBM +63.5MB/rank） | `Q4_DRAFT_LMHEAD_WO8=1` |
| G2 | `apply_greedy_argmax_npu.py` | 启用 vLLM Triton `greedy_argmax` NPU 路径 | `Q4_GREEDY_ARGMAX_NPU=1` |
| P1 | `apply_q4_shared_fused.py` | MoE shared-expert tail 融合（gate 并入 gate_up_proj + 单 Triton swiglu/gate + sigmoid-gate） | `Q4_MOE_SHARED_FUSED=1` |
| RG-v2 | `apply_q4_moe_router_gateup.py` | router fp32 GEMM + shared gate_up GEMM 合并（W_cat 385×2048） | `Q4_MOE_ROUTER_GATEUP=1` |
| candA | `apply_hc_gatemix_bs.py` | HC `_hc_gate_mix` 自适应 BLOCK_SIZE（bit-exact） | 默认开（`Q4_HC_GMIX_BS=0` 关） |
| candB | `apply_hc_catlass.py` | HC decode rows∈{1,4,6} CATLASS bf16 GEMV 快路 | 默认开（`Q4_HC_CATLASS=0` 关） |
| GBSA v2 | `apply_q4_gbsa_meta_tpl.py` | GBSA 元数据 template+idx9（decode FULL 图，免 per-step AI_CPU metadata） | `Q4_QSA_GBSA_META_TPL=1` |
| LI | `apply_q4_li_meta_zero.py` | LightningIndexer metadata → 缓存全零张量（该 op 实测恒返回全零） | `Q4_QSA_LI_META_ZERO=1` |
| arm1 | `apply_q4_gbsa_meta_lut.py` | draft rows=1 GBSA 元数据 LUT（2052×1024 int32，build ~0.7s/worker） | `Q4_QSA_GBSA_META_LUT=1` |
| arm3 | `apply_q4_qsa_compress_fast.py` | QSA compress+norm+MRoPE+store fast kernel | `Q4_QSA_COMPRESS_FAST=1` |
| GDNrecurr | `apply_q4_gdn_recurr_custom.py` | GDN recurrent decode AscendC custom op（T6/B1 24.45→12.18µs） | `Q4_GDN_RECURR_CUSTOM=1` |
| C1 | `apply_q4_gdn_norm_custom.py` | GDN post-norm gated-RMSNorm AscendC（读 strided z，省 LN + z flatten copy） | `Q4_GDN_NORM_CUSTOM=1` |
| C5 | `apply_q4_gdn_conv_ascendc.py` | GDN decode CausalConv AscendC（CANN 10.63→3.87µs + 免 contiguous 拷贝） | `Q4_GDN_CONV_ASCENDC=1` |
| H3a | `apply_q4_mc2_mask_fast.py` | `set_additional_forward_context` 的 mc2_mask 快写（缓存模板/命中跳过） | `Q4_MC2_MASK_FAST=1` |
| H5a | `apply_q4_gdn_pad_fast.py` | `_remove_spec_graph_padding_queries_uncached` 纯 Python 快路 | `Q4_GDN_PAD_FAST=1` |
| G4 | `apply_fused_vocab_embed.py` | fused vocab-parallel embedding（mask 链 + gather + masked_fill → 1 Triton kernel） | `Q4_FUSED_VOCAB_EMBED=1` |
| dense | `apply_q4_dva_dense_attn.py` | DVA decode GBSA → 自研 Triton dense attention（直接写 output，省 copy_） | `Q4_QSA_DVA_DENSE_ATTN=1` |
| G6 | `apply_fused_ag_layout.py` | TP all_gather 后直接写 `[A, world*B]` layout（省 Transpose） | `Q4_FUSED_AG_LAYOUT=1` |
| G3 | `apply_ple_conv_wtap_cache.py` | PLE conv wtap 缓存 | `Q4_PLE_WTAP_CACHE=1` |

### 3.6.2 资产（`assets/`）
- `assets/gdn_recurr_custom/`（`gdn_recurr_custom.py` + `gdn_recurr_ops.so`；AscendC 源 `assets/src/gdn_recurr_ext/`）
- `assets/gdn_norm_custom/`（+ 源 `assets/src/gdn_norm_ext/`）
- `assets/gdn_conv_custom/`（+ 源 `assets/src/gdn_conv_ext/`）
- `assets/hc_catlass/`（`hc_catlass.py` + `hc_ops.so`；源 `assets/src/hc_catlass_prod/`）

部署时把 `assets/*` 一并拷到 deploy 目录（容器内 `/workspace/deploy/`）；apply 脚本按默认路径读取（可用 `Q4_*_DIR` 覆盖）。

### 3.6.3 终态实测（容量态；同机单变量 A/B 后保留的栈）

| 指标 | **109** | **110** |
|---|---:|---:|
| 终态 start.sh（脱敏版…） | `c7ed0a37…` / md5 `b712cc2a…` | `a65e5b2c…` / md5 `529d9b77…` |
| acc8 step 中位 / 均值 | **17.51 / 17.55 ms** | **17.73 / 17.76 ms** |
| AL | 3.906 | 3.883 |
| bench essay / code / chat（r2–r8 中位） | 113.9 / **216.9** / 171.1 tok/s | 117.0 / **215.4** / 163.9 tok/s |
| 并发 c1 / c8 / c16 / c32（×2 均值） | 168.6 / 725.8 / 1,180.1 / 1,741.1 | 163.1 / 704.4 / 1,151.8 / 1,809.2 |
| GSM8K 50 / GSM8K 100 | 50/50（复测）/ 97/100 | 48/50（终检）/ 98/100 |
| needle 131K | PASS 10.74s | PASS 10.75s |
| KV / blocks | 5,639,008 / 7,502（不变） | 同 |

- **累计 vs 干净容量基线**：109 step 21.23→17.51（**−17.5%**）、code 182.2→216.9（+19.0%）、essay +18.6%、chat +19.0%；
  110 step 21.07→17.73–17.76（**−15.7~15.9%**）、code +16.6%、essay +20.6%、chat +17.6%；
  并发：109 +16.3/+10.1/+8.3/+8.1%，110 +12.6/+10.4/+6.6/+6.2%（c1/c8/c16/c32）。
- 组件贡献（109，step）：H3a+H5a −0.39、G4 −0.21、dense（trace −0.207）、C1 −0.26、C5 −0.245、RG-v2 −0.24；
  110 镜像 C1+C5+dense 合臂 −0.71。G6+G3 保留为对称 headroom（109 合并 A/B 中性；110 曾与 index_share 合计 −0.14）。
- 吞吐瓶颈与判读（profile 实测）：decode-only compute 16.495 → 15.059 ms/step（v1→v3）；
  **host 曾是门槛（useful≈18.1ms vs step 18.84）→ H3a/H5a/G4 后 useful≈16.3，device 收益才 1:1 进 step**；
  剩余 gap ≈ 行内 kernel dispatch/同步间隙（~1.2µs × ~2048 行）+ 3 replays（draft multi-step 已折单图）+ comm 固定税。

### 3.6.4 第二轮否证 / 回滚（已实测，不要重复）

| 项 | 结论 |
|---|---|
| H1a-F1 input_batch 3→1 Triton（`apply_q4_inputbatch_fuse.py`） | 否证（step 持平） |
| QSA fused projection（qkv_proj+index_qk_proj 合 2176 GEMM） | 否证（+0.35/+1.2ms） |
| C2a GDN in_proj CATLASS | headroom（−0.075~−0.09 未达 −0.1；2 次启动事故后修复） |
| C3 GDN beta/g strided | neutral 回滚 |
| DVA gather v3（`apply_q4_dva_gather_v3.py`） | neutral×2 回滚 |
| arm2 tpl-fast / store×2 / no-fill+QSA gate | 均 neutral 回滚 |
| C17 GDN prep fusion（`apply_gdn_prep_fused.py`） | −0.04 回滚 |
| MoE probs-prep + ST2 合臂 | −0.03 回滚（bit-exact、GSM100 99/100） |
| MTP fused norm+rope（D2 家族） | 108 parity 失败（q/k ~25–29% neq、>1ulp）→ 关闭 |
| HC 部分融合（cn+silu / MIX epilogue / draft 纯 AIV） | 否证（MIX 包装 +4.2µs；纯 AIV SyncAll 挂起） |
| index_share_for_mtp_iteration | GSM100 95/96 <97 → 回滚（AL 3.879 中性） |
| AL A1（num_spec 5→6） | AL +6.9% 但 step +1.46ms → tok/s −1.0% → 回滚（A2 不建议） |
| G5/G5b sampling、G3 单臂、remap-once v1/v2 | neutral/未生效 → 回滚（G6+G3 保留 headroom） |
| 行税主线（~1.2µs/行） | 兑现率仅 0.2–0.5×（C17/glue/store/no-fill+gate 一致） |

---

## 3.7 第三轮（Round-4）——eager 尾融合 + RG/shared catlass 小 GEMM + TTFT T3（容量态，2026-12-20）

> 第二轮（§3.6）之后的第三轮，目标「code 单流 230 tok/s」。**109 达成 234.9（错峰口径）**；110 227.9（接近未稳定）。两机同栈。
> 本轮判据更新为「**精度不退化 + 并发不退化 + 净收益**即可并入」（不设 0.1ms 硬门槛）。

### 3.7.1 新增补丁/资产（5 个补丁；均在 `configs/capacity/start.sh` 中按序 `--apply`）

| 编号 | 脚本 | 作用 | env |
|---|---|---|---|
| eager-G5b | `apply_greedy_finalize.py` | greedy-only sampling 快路（skip resample；2-launch verify） | `Q4_GREEDY_FINALIZE=1` |
| eager-tpl | `apply_q4_gbsa_meta_tpl_fast.py` | GBSA metadata template idx9 kernel int32/BLOCK16 快路（63→3µs） | 复用 `Q4_QSA_GBSA_META_TPL=1` |
| eager-nofill | `apply_q4_no_fill.py` | 跳过 QSA `out.fill_(-1)` 全宽 2051（下游只读前 515 列） | `Q4_QSA_NO_FILL=1` |
| RG/shared | `apply_q4_rg_shared_catlass.py` | 小 GEMM catlass：merged router+shared_gate_up W_cat 385→pad416 fp32-out；shared-down [rows,64]×[2048,64]；bit-exact | `Q4_RG_SHARED_CATLASS=1`；asset `assets/rg_shared_custom/` |
| T3 | `apply_q4_dva_union_hoist.py` | DVA prefill union-batch L1-probe hoist（20→2 D2H sync）+ skip-zero；plugin-only | `Q4_DVA_UNION_HOIST` / `Q4_DVA_SKIP_ZERO`（default on） |

> 实机 109/110 的 start.sh 中 `apply_q4_gbsa_meta_tpl_fast.py` / `apply_q4_rg_shared_catlass.py` / `apply_q4_dva_union_hoist.py` 是早前 apply 一次后持久化在容器写层（不在每次 boot 重放）；仓库版把 5 条都放进 start.sh（均幂等，便于新机复现；与 §3.6 的 hc 引导 hook 同理）。
> T3 改的是上游 DVA 的 `/opt/qsa_dva/qsa_dva_plugin.py`，需先按 §3 安装 DVA。RG/shared 的 `.so` 在 `assets/rg_shared_custom/`。

### 3.7.2 终态实测（容量态）

| 指标 | **109** | **110** |
|---|---:|---:|
| start / plugin | `4ef0a795`/`4788f176` + plugin `92fe0e8e` | `3f3a08ee`/`54848090` + plugin `92fe0e8e` |
| **code 单流 bench**（错峰 code-only×8 中位） | **234.9**（range 223.0–244.2；7/8 ≥231） | 227.9（range 220.3–238.8；3/8 ≥230） |
| essay / chat（终态验收 r1–r12 中位） | 120.6 / 171.5 | 121.0 / 168.8 |
| acc8 step 中位 / 均值 | 16.781 / 16.787 | 17.15 / 17.16 |
| AL | 3.857 / 3.868 | 3.904 |
| TTFT44 warm | 132.0 ms（−17.5） | 142.3 ms（−21.3） |
| 并发 c1/c8/c16/c32（终态验收） | 171.0 / 742.85 / 1,168.55 / 1,830.35 | c1 175.4/171.6、c8 680.1/681.3、c16 1109.5/1110.7、c32 1772.7/1748.9 |
| 质量 | GSM50 50/50、GSM100 97/100、needle 131K PASS、safety、verify ALL_OK | GSM50 50/50、GSM100 100/100、needle PASS、verify ALL_OK |

- 累计 vs 第二轮终态（17.51 / 17.73–17.76）：109 step **−0.73ms（−4.2%）**、code +8.3%；110 step −0.58~−0.6ms、code ~+5.6%。
- 口径：230 结论用**错峰/静默**（两台同时压测互扰约 −12 tok/s）；code bench 波动大（205–244）；acc8 稳健口径 16.78/17.15 vs「step≈16.51」仍差 0.3–0.5ms。

### 3.7.3 方法学（本轮新教训）
- restart 后 ~2min 冷瞬态（acc 前 2 批、conc c16/c32、bench r1–r2 偏高）→ A/B 须 warmup≥256tok 或丢前 2 批/首轮。
- `acc_measure_any` 的 step = wall/drafts，含 prompt prefill → T3 的 acc8 −0.14 是 TTFT 折算，非 decode per-step。
- prefix-cache 的 APC block=768 token：长 prompt「unique-nonce」若只在首块加 nonce，会被 block1+ 命中（1536 tok）→ 必须逐块唯一 filler + 核 `prefix_cache_hits_total` delta=0（真冷 1816 ≈1.13s@2084 tok）。
- profiler 放大是**加性 per-block**（~0.12µs/block），不是统一倍率。

### 3.7.4 第三轮否证 / 回滚（已实测，不要重复）

| 项 | 结论 |
|---|---|
| DVA v4 shrink_cast（int64 positions + 尾截断 guard） | −0.06（未达 −0.10）→ 回滚（cast 部分 bit-exact 可 headroom） |
| GDN 融合包（C2a+prep v2+arm2 tpl） | −0.005 → 回滚 |
| target lm_head weight-only int8 | step +0.04、AL −0.054、GSM50 48/50 → 回滚 |
| MTP fallback 两段式（0 ulp） | real neutral（−0.093 mean/−0.025 median）→ 回滚 |
| draft lm_head WO8 off（AL 探针） | AL −0.041 → AL 线关闭 |
| QSA LIv2 自研（per-head ReLU root-cause） | long-path 0.6–0.7ms@32K → 容量退化+行税 → 关闭 |
| GMM T1（tiny-M scalar 削减） | tensor_list op bit-exact 但仅 −0.9µs → 否证/暂缓 |
| HC_GEMV 冷态优化 | 生产冷读 1.55–1.66ms；NZ −0.058 → 关闭 |
| mamba-align / TTFT T1-T2 / QSA tx 余项 | 关闭（≤0.3ms 或已 1×/step） |
| DVA hoist 首版（cache key 含 per-layer dva_base） | no-op bug → 作废（修好=T3） |
| 上游 #25183（GDN metadata reuse，followers=2） | TTFT flat → 回滚 |
| 上游 #26755（GDN prefill boundary transpose） | A2 910B4 ≈0（仅 T≥4096）→ 否证 |

### 3.7.5 下一轮候选（headroom）

- 上游 vllm-ascend main P0/P1 剩余：`#26204`（union prefill metadata 跨层复用）、`#26964`、`#26377`、`#26924`、`#24626`（CANN `union_sparse_gen`）、`#22538`（HC prefill rows≥512）、`#25143`（shared gate add）、`#25858`（零排序 top-k/top-p，**条件候选**：仅非-greedy 采样；需先解 A2+CANN9.3 UB overflow）。
- DVA castonly 0.055、LIv2 root-cause/asset、HC_GEMV int8、GMM T1 专项、110 code 差 2.1。
- 战略选项：升级 `v0.35.0rc` / upstream-port 分支。

---

## 3.8 第四轮（Round-5）——保留 DVA17 + vLLM 原生 KV offload（`--kv-offloading-size 128`，16 GiB/rank，L1-only）（2026-12-20）

> 目标：在**不动 DVA17 容量层**（5,639,008 tokens / 5.38×@1M）的前提下启用 vLLM 原生 CPU offload
> （`--kv-offloading-size 128` → TP 总和 128 GiB = **16 GiB/rank**）。**110 为 C 终态**（109 保持 Round-4 终态未动）。

### 3.8.1 为什么之前「不适配」（两层硬冲突）

1. **DVA 分层布局**：offload connector 的 `_make_int8_block_view` 要求每层 `num_blocks×factor` 个 device 物理页；
   DVA 的 QSA_MAIN 只有 L1 800 块（800×6=4800 页），L2 6702 块在 **host DVA slab**（K4V4 压缩、dva_base 寻址、非 device tensor）→
   `ValueError: KV cache tensor has too few physical blocks: shape=(4800,128,1,256), num_blocks=7502, physical_blocks_per_manager_block=6`。
   （关掉 DVA（`QWEN4_QSA_DVA_OFFLOAD=0`）可绕过——但 acc step +2.87ms、容量 −54% → 不采用。）
2. **Qwen4 交错 K/V**（DVA-off 时暴露）：`make_qsa_kernel_page_cache` 的 (key,value) 是 K/V 交错 kernel-page（stride=pair_bytes）
   → `ValueError: Cannot coalesce a non-contiguous Ascend KV cache layout: stride_bytes=131072, physical_block_bytes=65536`。

### 3.8.2 C 方案（L1-only offload）

- **只 offload QSA-main 的 L1 800 块（block id < 800，HBM bf16）**；L2 的 6702 块留在 DVA 自己的 host DRAM 层（已 host，不重复卸载）；
  `kv_cache_config.num_blocks` 仍 7502（并发容量 5.38× 不变）；offload 是 **prefix cache 内容容量**扩展。
- 新增 4 个补丁（`patches/`，在 `configs/capacity/start.sh` 中按序 `--apply`）：
  1. `apply_kvoff_c_plugin.py` → `/opt/qsa_dva/qsa_dva_plugin.py`：导出 `qsa_dva_l1_blocks/qsa_dva_l1_free_reservable/qsa_dva_reserve_l1/qsa_dva_release_l1/mark_offload_load_request/unmark_offload_load_request` + coordinator 发布 QSA pool/L1 块数；
  2. `apply_kvoff_c_connector.py` → `vllm_ascend/.../kv_offload/native/offloading_connector.py`：per-layer `num_blocks_eff`（QSA main `.attn`→800；compressed→7502；GDN 864；PLE 512；QSA_RAW 排除）+ unpadded coalesce；
  3. `apply_kvoff_c_config.py` → vLLM `offloading/config.py`（worker_kv + `l1_block_limit`）& `kv_offload/config.py`（`OffloadingGroupConfig.l1_block_limit`）；
  4. `apply_kvoff_c_scheduler.py` → vLLM `offloading/scheduler.py`：复合键 `(group_idx, block_id)`（DVA 各池 block id 编号从 0 起、跨池重号）、store 过滤（QSA-main block ≥800 不 store）、load gating（`qsa_dva_l1_free_reservable()` cap hit chunks，dst block <800 校验）。
- 启动参数：`--kv-offloading-size 128`（GiB 总 / TP8 = 16 GiB/rank）。

### 3.8.3 终态实测（110；C 态）

| 项 | 值 |
|---|---|
| start | `c8462a7a`（3f3a08ee + `--kv-offloading-size 128`；DVA_OFFLOAD=1/DVA_GB=17/HBM_BLOCKS=800/KV_MODE=6） |
| 补丁 shas | plugin `d07d4aa4` / connector `5983ac02` / offloading cfg `58fe409a` / kv_offload cfg `8924018e` / scheduler `ba682a10` |
| DVA | 7502 = L1 HBM[800] 6.45GiB + L2 Host DVA[6702] 16.87GiB；**KV 5,639,008 / 5.38×@1M 不变** |
| offload | `AscendOffloadingConnector×8`、`CPUOffloadingSpec×8`、`Allocating 54 CPU tensors×8`；`config_info` **1240 chunks / 949,076 tokens / 137.34GB**（名义 16GiB/rank；实际有效 13.3GiB/rank，F3 sizing 双计 20% 待修） |
| 功能 | 2071-tok prompt×3：store 184.287MB → **CPU_to_GPU load 184.287MB/req**、`external_prefix_cache_hits=1536/req`（2 reload=3072）、三次输出 hash 全同、答案 7391 正确 |
| 容量 | 5,639,008 + 949,076 = **6,588,084 tokens（≈6.29×@1M，+16.9%）**；F3 修后预期 1491/1.141M → ≈6.78M（6.47×@1M） |
| 质量 | GSM50 **49/50**、GSM100 **96/100**（flaky）、needle 131K PASS（TTFT 10.29s）、verify ALL_OK/ERROR 0 |
| 性能 | acc8 step med 20.60 vs 17.055（**+3.5ms**，但 AL 3.833≈基 → decode 未退化；CPU load prefill 语义）；bench r2–r8 中位 essay 116.5(−3.7%)/code 210.1(−6.2%)/chat 171.5(+1.6%)；conc c1 147.7/162.9（低）/c8 695.6/723.9/c16 1162.1/1193.7/c32 1763.0/1605.4 |

### 3.8.4 已知 caveats / 下窗

- **F3 sizing 双计**：worker_kv 13.844MB/worker（真值 11.518MB，GDN/PLE 被计两次）→ 1240 chunks；修后 1491/1.141M；有效 pinned 13.3 → 16GiB/rank；
- **prefix-retention**：offload store 释放 GPU prefix 块 → 重复 prompt 走 CPU load（0.34s/2 chunks）→ acc wall +3.5ms；需「可命中不释放 / 仅超容量时 store」策略；
- **bench essay/code −3.7/−6.2%**、GSM100 96/100 flaky → 需 clean 复测 + `STORE=0`/`LOAD=0` 对照；
- 回滚：`ab_rollback_kvoff_c_110.sh`（3bcaecdb）→ 3f3a08ee/54848090 + plugin 92fe0e8e → gate ALL_OK；
- 备选：A（`QWEN4_QSA_DVA_MAX_BLOCKS=7154` → L2 精确 15.997GiB/rank，非 native 接口）；B（DVA-off + native offload；acc +2.87ms、容量 −54% → 判负）。

---

## 3.9 第五轮（Round-6）——每 rank 32GiB + connector fastpath + acc 口径（容量态，2026-12-20）

> 在 §3.8（Round-5：DVA17 + native KV offload L1-only）基础上：
> ① `--kv-offloading-size 128 → 256`（TP8 总和 256 GiB = **32 GiB/rank**）；
> ② connector fastpath（A1/A2/A3）：QSA/PLE layerwise hooks 对非 layerwise connector 早退、worker 空 metadata 跳 connector plumbing、scheduler `build_connector_meta` 无 work 快路径；
> ③ 修正 acc 测量口径（warmup + 顺序敏感性）并定位 acc +3.5ms 的成因。

### 3.9.1 新增补丁（`patches/`）

| 脚本 | 目标 | 说明 |
|---|---|---|
| `apply_kvoff_c_fastpath.py` | `vllm-ascend/.../attention/utils.py` | A1：`wait_for_kv_layer_from_connector`/`maybe_save_kv_layer_to_connector`/`notify_kv_cache_written` 对非 layerwise connector（OffloadingConnector 无 layerwise hook）直接 return；env `Q4_KV_OFFLOAD_C_FASTPATH` 默认 1 |
| `apply_kvoff_c_fastpath2.py` | `vllm/v1/worker/gpu/kv_connector.py` + `offloading/scheduler.py` | A2/A3：worker pre/post/finalize 空 metadata 快路径；scheduler `_build_connector_meta` 无 work 快路径（env-gated） |
| `apply_kvoff_c_config_clean.py` | 可选 | 从 config 58b9401e 剥掉一次性 `[q4-kvoff-c-debug]` 打印（→2a7261c1） |

> `--kv-offloading-size` 为 TP 总和 GiB：256 / 8 = 32 GiB/rank。

### 3.9.2 终态实测（110 终态；gate ALL_OK）

| 项 | 值 |
|---|---|
| start | `89bbc3c3`（= Round-5 C 态 + `--kv-offloading-size 256` + fastpath） |
| 补丁 shas | plugin `d07d4aa4` / connector `5983ac02` / offloading cfg `58b9401e` / kv_offload cfg `8924018e` / scheduler `a6c45050` / gpu kv_connector `536d2135` / utils `ba37f321` |
| DVA | 7502 = L1 HBM[800] 6.45GiB + L2 Host DVA[6702] 16.87GiB；**KV 5,639,008 / 5.38×@1M 不变** |
| offload | `kv_offload_config_info`：**2481 chunks / 1,898,917 tokens / 274,785,239,040 B**（名义 32 GiB/rank；实际 pinned **25.17 GiB/rank**）；`Allocating 54 CPU tensors×8` |
| reload | 2071-tok×3：CPU_to_GPU 184,287,232 B/req、`external_prefix_cache_hits` 1536/req、hash 一致、答案 7391 |
| 容量 | **5,639,008 + 1,898,917 = 7,537,925 tokens（≈7.19×@1M，+33.7%）** |
| acc | **clean warm ≈ 17.25–17.45 ms（≈base 109 16.99 / 110 17.055）**；probe decode-step 16.93；reload 后 warm 恢复 17.85–18.05（~2–3 min） |

### 3.9.3 方法学（acc +3.5ms 定位）

- acc prompt 仅 44 tok + 512 gen = 556 < 768 chunk → acc 全程 **0 store/load**、无 prefix 命中（base 同 0）→ 与 offload / CPU load 无关；
- **+3.5ms 组成**：冷瞬态 ~2ms（health 后前 1–2 批 19.5–21）+ connector 真开销 ~1.5–2ms（纯 C warm 18.7–19.9 vs fastpath warm 17.25–17.45）；
- **判据**：health 后 warm 60–90s / 2–3×512 请求；**acc 排在 reload/长请求测试之前**（或 reload 后 warm ≥2–3 min）；acc8×2 弃前 2 轮；同时记录 `decode_time/drafts`（decode-step）与 wall-step/AL/tps；
- **F3 账更正**：`2481 / 1,898,917` 正确（Mamba `sliding_window=1` 仅末 chunk：2-chunk reload 每 worker = 2×9,191,424 + 1×4,653,056 = 23,035,904，×8 = 184,287,232 精确）；「2983」为 2-chunk 总÷2 的误算，已撤；实际 pinned 25.17 GiB/rank（worker_kv 把 30 个 GDN 层名 vs canonical 10 slots 去重，虚高 ~27%）；
- 下窗可选：F3-v3 去重（→3153 chunks / 2,413,255 tokens / 有效 31.99 GiB/rank / 总 8,052,263，+42.8%）。

---

## 3.10 第六轮（Round-7）—— S9：关闭 fast compress 修 109 c8 prefill / c8 +10–11%（容量态，2026-12-20）

### 3.10.1 发现与修复

- 109 独有的 `apply_q4_qsa_compress_fast.py`（`Q4_QSA_COMPRESS_FAST=1`）fast compress kernel 在 **prefill 大 rows（352/704）反退化**：
  c8 prefill **0.565 → 0.186–0.192 s/req**（warm 0.211）；110 无该 patch、走原 kernel 0.203。
- 修法（config-only）：**`export Q4_QSA_COMPRESS_FAST=0`**（patch 保留、env=0 走原 kernel）→ 109 终态 start `66c1c279`；
  110（无该 patch）无需动。

### 3.10.2 实测（109；S9 落地后，warm）

| 项 | 值 |
|---|---|
| 单流主判（code-only×8 中位 warm） | **234.2**（bench.py code r1–r8 中位 228.7 交叉） |
| 并发 code c1/c4/c8 | 227.6 / 587.8 / **959.2–979.0**（c8 +10–11% vs 872–880；**C8 Base 963 达标**） |
| c8 prefill | 0.186–0.192 s/req（vs 0.565） |
| warm acc8×2 | 17.0–17.1；AL 3.8–3.93；verify ALL_OK |

### 3.10.3 否证 / headroom（本轮实测；勿重做）

- **HC_GEMV int8**（108 micro −0.55ms 潜力）：E2E v1–v4 四连坑——hook 包基类（HC 用 subclass `AscendUnquantizedLinearMethod`）→ Dynamo `int(SymInt)` 特化 token 维 → int8 Mmad **M-tile=32 行**（rows>32 只算前 32 行）→ v4 rows>32 bf16 fallback 链慢于原 `_hc_catlass` → **E2E 负**（bench 213.1 vs 218.3、c4 −5%、c8 −10%）→ 回退，记 headroom。
- **W8A8-GDN overlay**：否证（实测 +1.06–1.66ms/step 变慢；「−1.6ms」为误读）。
- **GMM T1 / K6–K7**：否证；**#24952** 降级 P3。
- **D1 dense vs CANN GBSA**：**dense 胜**（CANN c4 −4~−6%、c8 −2~−5%）→ 保 `Q4_QSA_DVA_DENSE_ATTN=1`。
- **LIv2 短折叠**：回滚（单流 0%、c8 +2.5% 噪声；needle FAIL 根因 hint 的 `seq_lens_cpu` 是 chunk 级 → 长 ctx 误开）→ headroom（需总长 gate）。
- **connector/offload 固定开销**（Arm A：C 全栈仅删 `--kv-offloading-size`）：**C1-only +1.5–3%**（warm acc 17.74→16.03；c4/c8 步长不变）；**pin 排除**（`Q4_KV_OFFLOAD_PIN=0` ≈ C）；connector Python 仅 **0.15–0.16ms/step**（sched 73µs + worker 75–90µs）；余额在 NPU/同步 → headroom；pageable reload 可用（load 0.344s，+6%）；lean v2（env `Q4_KV_OFFLOAD_C_LEAN=1`）headroom。
- 未做/未测：rows-gated fast compress（`Q4_QSA_COMPRESS_FAST_MAX_ROWS=128`，108 16/16 验证过、未上机）；109 trace（S9 后）未采；配置/调度扫参、cudagraph sizes、MTP@conc、prefix-retention、F3-v3 留后续。

### 3.10.4 C1 250 口径与现状

- **主判 = code-only×8 中位（warm）**；bench.py code r1–r8 中位（warm）交叉。
- 109 post-S9 **234.2 → 距 250 差 +6.8%**；110 C256 bench 218.3 交叉（code-only 209.3 偏冷/噪声）→ +14.5%。
- 本轮候选叠加未达 250（HC int8 未兑现；其余小项约 +1–2%）；剩余：trace decode 微项、上游小项、A1+A2 DVA gather、A4 union host。

### 3.10.5 资产：RG/shared small-GEMM catlass 源码（TP4 自行编译）

- 源码 + build 脚本见 [`assets/src/rg_shared_custom/`](assets/src/rg_shared_custom/)（README 含 TP4 的 shape/tile 调整与重编步骤）。
- 预编译 `.so`（`assets/rg_shared_custom/hc_sm_gemm_ops.so`，sha `c3c699d5…`）只对应 **TP8** shape：RG `K=2048,N=385`（pad 416）→ variant 1；shared-down `K=64,N=2048` → variant 7。
  **TP4** 须按本机单 rank shape 改 `rg_shared_custom.py` 常量/guard 与 `hc_gemv_variants.cpp` 的 tile 变体后 `bash build.sh` 重编（不匹配时 guard 自动回退原路径，不崩但无收益）。

---

## 3.11 第七轮（Round-8）—— F3-v3：GDN 别名去重 → CPU tier 3,153 / 总 8,052,263（+42.8%）（2026-12-21 00:27 收口）

- **背景**：Round-6/7 的 CPU offload tier（`--kv-offloading-size 256`，L1-only）按「GDN 30 层名」计 2481 chunks / 1,898,917 tokens / 25.17 GiB/rank pinned；实际 30 个 GDN 层名只对应 10 个 canonical unique pages（3 组同签名）→ worker_kv 双计。
- **修复（F3-v3）**：worker_kv 按 canonical unique pages **10,895,360** 口径（debug 核：f3v3=1）→ **config_info 3153 chunks / 2,413,255 tokens / 274,824,560,640 B**；**pinned 31.994 GiB/rank**（名义 32 GiB/rank）；**总前缀内容容量 8,052,263 tokens（7.68×@1M，+42.8%；Round-6 为 7,537,925/+33.7%）**；**KV 5,639,008/7502 不变**（DVA 7502/L1 800/L2 6702 不变）。
- **判据（全过 → KEEP）**：config_info 3153/2,413,255/274,824,560,640 ✓；debug 10,895,360 ✓；reload ✓（CPU_to_GPU 184,287,232×2、hash `e25f…`×3、ans 7391）；**bench code 228.3 / code-only 224.3**（单流不劣化）；GSM50 **50/50**、GSM100 **97/100**、needle PASS；**acc 17.3/17.4**；verify ALL_OK；**MemAvailable 1249 GiB**。
- **110 终态**：start **`2bb4901f`**（`F3V3=1`；config **`c3386020`**；plugin `d07d4aa4`；model.env `d2c5f174` 16384）→ health 200@00:24:22 / verify ALL_OK / **gate 110 ALL_OK**。
- **109 终态**：start **`66c1c279`**（`Q4_QSA_COMPRESS_FAST=0` override；qsa `4ed66201`）→ **gate 109 ALL_OK**。
- **Round-8 净结果**：**KEEP = 109 S9（c8 +7–11%、prefill 0.565→0.26、c1≈）+ 110 F3-v3（容量 +42.8%、KV 不变、bench 228.3/code-only 224.3、reload ✓、GSM50 50/50、GSM100 97/100、needle PASS、acc 17.3/17.4）**。
- **末臂 batch=32768 扫参判负已回**（bench 222.9 / code-only 217.6 −3–4%；conc c4 550/554、c8 948/922；acc 17.6）→ 还原 16384 → restart → gate ALL_OK。

## 3.12 第七轮（Round-8）—— trace 结论 / 否证·headroom / 250·C8·未跑项

### 3.12.1 109 trace（`prof/ROUND8_TRACE.md`；S9 后 compress=0；5 sessions code c1/c4/c8 + chat c4/c8）
- **β 归因（bs1→bs4→bs8 非 generic +9.41ms/step）**：**MatMulV2 +39.5%（含 HC GEMV 路径切换）> MoE +32.5% > HC +17.0% > QSA +8.3% > GDN +6.4% > DVA_gather +6.2% > DVA_dense +5.5% > draft_lmhead/sampling；HC_GEMV 路径切换抵消 −20.9%**。
- **HC GEMV bs≥4 改走 MatMulV2**（直接证据）：c1（M=6）`hc_catlass_down/up` 1.03+0.98ms/step（95 次）；c4（M=24）`"24,8192;272,8192"` 1.41 + `"24,256;8192,256"` 1.01；c8（M=48）1.61+1.08 → MatMulV2 域 +3.72ms 大头；**HC int8 只 rows≤32 命中（c1/c4）；c8 fallback** → v4 c8 −10%；v5 净不确定 → headroom。
- **verify rows=6B 实证**（6/1、24/4、48/8；192/384 副）；**cudagraph FULL replay** ~2/步（draft）+1/步（ascend），无 fallback 证据。
- **行税**：MoE 3.66→5.62→6.72；HC combine/gate/silu 1.64→2.67→3.24；GDN Recurrent 0.42→0.77→0.93；DVA_gather 0.45→0.64→1.03；DVA_dense 0.34→0.61→0.86ms/step（micro 1.25@vis556/4.1@vis2048 长 ctx；D1 CANN 否）；LIv2 0.49（headroom）。
- **prefill host**（c4 3 窗/c8 2 窗，分块+decode 交织）：`aten::item` 5.96/106/32ms、`_q4_dva_union_l1_flags` 6.5/107/33、`_run_dva_union_batch` 19/146/58 → **A4/routeA 有 trace 支撑**（A4 E2E 判噪声；routeA 未 A/B）。
- **结论**：trace **无「−0.3–0.7ms 单一未做 decode 大项」**；host decode 小项（copy_ 1.45–1.63ms/48–59 次等，profiled）不单立；长线=MoE/HC-GEMM(M-tile≥32)/GDN 重写/P2 #27093。

### 3.12.2 否证 / headroom（Round-8；同机单变量 A/B；负者已回滚）
| 项 | 结果 | 结论 |
|---|---|---|
| A1+A2 DVA gather（`c15c5864`） | conc c8 877/923 vs C 964/960；c4≈；bench 214.7；code-only 213.5 | 否→revert |
| A4 union host fast（`c8f30d1a`） | bench 221.0/code-only 221.9 vs base 214.7/213.5（+2.9%/+3.9%，±4% 噪声）；无同口径 TTFT 基线 | 噪声→revert |
| #26204 pair（`8362ac13`） | 长 TTFT −0.7/−0.3% 仅；吞吐 −0.7–4.6% | 否/headroom |
| #22538（`5a350d00`；108 bitwise 全过） | 长 TTFT rep1 3.574/5.007 vs 3.502/4.980 无改善；bench 215.1/code-only 221.3；GSM50 48/50 | 否/headroom |
| lean v2（`6caac988`） | bench 224.7/code-only 223.7（3 次中位）；c4 534/573 | 无益/headroom |
| 109 rows-gate（`74b1c2f3`/qsa `20a1ecab`；`MAX_ROWS=128`） | code-only 229.7<234.2；bench 227.2<228.7；c8≈S9（946.4） | revert→S9；headroom |
| batch 32768 扫参 | bench 222.9/code-only 217.6（−3–4%）；c4 550/554；c8 948/922 | 否→回 16384 |
| batch 65536 扫参 | bench 223.2/code-only 215.9（−3–4%）；c4 550–571；c8 950–929 | 否→回 16384 |
| async off 扫参（`9c62c982`） | bench 221.7/code-only 223.3；c4 532–583；c8 896–960；acc 17.5–17.8 | 否→回 async on |
| HC int8 v4/v5 | v4：bench 213.1、c4 −5%、c8 −10–11%（rows>32 fallback 慢）；v5：rows6 +0.78µs 慢/rows24 −2.63µs/rows32+6.4µs | headroom（250 不计 HC） |
| LIv2（`fecf86b6`/hint `3743616d`；3 gate bug） | hint arm 单流 0%（217.1 vs 216.0）、c8 +2.5% 噪声；needle 11.7K FAIL 系 chunk 级 hint | headroom |
| D1 dense vs CANN GBSA | CANN c4 −4~−6%、c8 −2~−5%；调参 ±2–5% 中性 | dense 胜（保 `DENSE_ATTN=1`） |

### 3.12.3 C1 250 / C8 Base / 未跑项
- **C1 250（绝对目标、109 主攻）**：主判 code-only×8 中位（warm）；109 post-S9 **234.2 → +6.8%**（bench 228.7 +9.3%）；110 终态 F3-v3 **224.3 → +11.5%**（bench 228.3 +9.5%）；C256 base 单跑 213.5/214.7（欠暖 209.3 作废）；**F3-v3 bench 228.3 ≈ ArmA 227.5 → 「C 固定开销 −8.8%」归因降级噪声/待 ABBA**；无 HC 下限 109 238–242/110 229–236。
- **C8 Base 下调（GO）**：109 **c8 ≥963 已达成（969.1）**；**110 改可达口径相对 C256 ~962 提升 +2.5–5%（≈985–1010），不对 1058 硬性**；chat 不设硬性（AL≈2.9 vs code 3.8–3.9）；如实记「trace 无短项」。
- **C-vs-ArmA ABBA（已跑；110 同窗）→ 无显著回退**：A（F3-v3 offload ON `2bb4901f`）code-only 219.3/233.0（均值 226.2）/bench 225.4/acc 17.35–17.45；B（ArmA 删 flag `1c54d2a5`）212.1 冷/224.7（均值 218.4）/bench 224.9/acc 17.0–16.95 → bench −0.2%、acc +0.42ms（2.5%）、code-only +3.6%〔B1 冷拉低〕→ <±3–4% → **判无显著回退；−8.8% 疑点收掉**。
- **扫参（已跑，全否）**：batch 32768/65536、async off → 保持 16384+async on；**未跑**：`max_num_seqs=16`（conc≤8 预期 no-op）、`cudagraph sizes bs4/8`（需源确认默认 capture 尺寸）、**routeA host**（等 apply sha）；prefix-retention；上游 #26047/#25235/#25143/#24626/#26924；#27093 gated（P2）；长线 MoE/HC-GEMM/GDN 重写/v0.35。
- **最终 gate（01:13）**：110 `2bb4901f`（async 在/env `d2c5f174` 16384/F3V3=1/config `c3386020`/plugin `d07d4aa4`）health 200@01:12:47 → verify ALL_OK → **gate 110 ALL_OK**；109 `66c1c279` → **gate 109 ALL_OK**。
- **gamma 记录**：基础同 Round-7（末位状态两机 gate 双 ALL_OK；详见 `prof/ROUND8_CANDIDATES.md`、`prof/ROUND8_REPORT_AH_DRAFT.md`、`infra/r7_baseline/ROUND8_INFRA2_FINAL.md`）。

## 3.13 第八轮（Round-9）—— 容量：K1-384 + S1 源码级池右尺寸（KEEP）；L1↑ 扩容线关闭（2026-12-21）

- **改进点**：容量优化聚焦 **L1(HBM) 池右尺寸（源码级）** → K1-384 + S1；L2(DVA)/L3(offload) 扩容不投入。
- **KEEP**：
  - **K1-384（config-only）**：`--kv-offloading-size 256→384` → CPU tier **4,730 chunks / 3,620,266 tokens / 412,280,422,400 B（384GiB；pinned 48 GiB/rank）**；**总 9,259,274（8.83×@1M，+15% vs R8 8,052,263）**；KV 5,639,008/7502 不变；C1 226.5≈base；L3 扩容收益低→保持 384；**K1-512 判负**（C1 −2.5~−4%/bench −7~−8%；CPU tier 上限 384）。
  - **S1 源码级池右尺寸（apply `2b17543d`→B 热修 env）**：**GDN 768 / PLE 288 / SCRATCH_ROWS 192 / SCRATCH_MB 448**；**固定池 reclaim −0.368GiB**（free +0.37–0.47GiB）；start `bf2d5ebb`/plugin `be5ca6dc`/conn `5983ac02`/cfg `c3386020`；110 终态（R9）= S1。
- **判负/关闭**：**GB34**（DVA_GB34→KV 10.71M/14,254 blocks/总 14,334,532，达预期但 L2 扩容收益低→撤回归档）；**H2 L1 1300/1250**（conc c8 848–900/888–924 vs base 964/960 → −5~−11%，随 L1↑ 单调变差）；**H3b batched 16384→8192**（c8 prefill 2.5×/c8 −7.5~−8.5%）；**H3c graph 4096→2048**；**S1e auto-L1 842**（L1 842/总 9,290,844；c8 prefill 2.6–3.2×→conc −8.5~−11%、TTFT 2K/8K +66~+200%）→ **L1↑ 扩容线关闭**；**K5 压缩/格式取消**；**CJ-8 外部池否**（DVA17 `pool_worker.py:531 AssertionError`）。
- **资产**：S1 apply `2b17543d`（plugin `be5ca6dc` + conn `8838beac` + cfg `7ac59033`）；S1e `b262ad1f`；config.py:76 / conn getter / MAX 硬化 / 全树 env int() 清单 / revert byte-clean；S4a/S4b 审计留后续。
- **gate 109 `66c1c279` / 110 `bf2d5ebb` 双 ALL_OK**。

## 3.14 第九轮（Round-10）—— 吞吐战役：109 R10 栈 + 110 行税包终态；c4 +5–9%/c8 +4–5%；C1 ≈229–230 未达 250（2026-12-21 15:33 收口）

- **改进点**：转向吞吐优化——目标 C1 单流 250 tok/s、C4/C8 并发 +20%。
- **终态**：
  - **109 = `7c6c297e`（R10 栈）**：li `4a513539`/ia `5482b68f`（routeA v3）+ hyper `b2df6f69`（HC_BS4）+ hc.py `93c059ea`（HC glue v2）+ gdn so `3e0cc447`（GDN norm tpT2）+ gather csrc `7d94672f`/so `f22e3ed9` + plugin `92fe0e8e`；env `ROUTE_A=1`+`GDN_NORM_CUSTOM=1`+`COMPRESS_FAST=0` override；KV 5,639,008/7502；CPU 2,413,255。
  - **110 = `7e9ca5c6`（行税包终态）**：plugin `be5ca6dc`/li `4a513539`/ia `5482b68f`/hyper `b2df6f69`/hc.py `93c059ea`/gdn so `3e0cc447`/gather csrc `7d94672f`；env `GDN_NORM_CUSTOM=1`+`Q4_QSA_ROUTE_A_HOST=1`+`Q4_HC_BS4=1`+`Q4_QSA_S1_RIGHTSIZE=1`；KV 5,639,008/7502；CPU 4,730/3,620,266；总 9,259,274。
- **KEEP 结果**：**109 R10 栈**：routeA v3（11→1 真命中，li_prep hits 88.5%；hit-but-small-gain +~2.3% code-only）、gather v3、GDN norm tpT2、**HC_BS4**（bf16 M-tile 16/32/48 GEMV；c4 −0.90ms/+3.5–4%、c8 −0.74ms/+2.4–2.7%、C1 0）、**HC glue v2**（silu 8-row+gate_mix rows≥8+combine_norm rpl2；c4 +1.3–1.7%、c8 +1.9–2.6%、C1 0；bitwise eq）；**实测 c4 +5–9%（585–628 vs base 556–579）、c8 +4–5%（992–1016 vs 950–967）；C1 ≈228.6–229.3≈base（−0.3% 噪声）；bench 220.7 base/214.8·228.5 R10；GSM50 49/50、GSM100 98/100、needle PASS**。**110 行税包**（复合臂 routeA v3+HC_BS4 + 行税包）：c4 597.3（+6.1% base/+3.6% 复合）、c8 1000.75（+6.7% base/+1.7% 复合）、bench 222.3、C1 217.2/227.9、probe c8 decode_step 27.00（−1.2–1.6ms）、GSM50 48/50、GSM100 97/100、needle PASS。
- **否证/headroom**：**A4（`f788ed13`）** TTFT 750K +0.25%/131K −0.7%/code-only 217.8/217.9≈base → neutral → 回退，DVA host 线关闭；**CJ-5 TP_SHARD_QLI NO-GO**（LIv2 单 call ~680µs 固定开销、分片 ≤0–10µs/call+allgather 50–82µs/call → 净负）；HC combine_norm #22538 headroom（rowwise 慢/2D RP 300µs/带宽受限）；GDN recurrent tiling 已最优；routeA v3 理论 1.7–1.8ms/step 高估（hit-but-small-gain）；retention v2b 低优先；#27093 P2；S4a/S4b 不排；K5 取消。
- **未达**：**C1 250 未达（109 ≈229–230 需 +8–9%；110 217–228 需 +10–15%）**；**C4/C8 +20% 未达（短窗 +4–9%）** → Round-11：c1 HC catlass tune（−0.3–0.5ms/+2–3%）、MoE 行税 kernel（c8 6.72ms；−1–2ms 估）、CJ-3 multistream、#27093 gated、上游 #25143/#25671/#27040、lean/扫参；C1 250 短中期 +6–12%（边界），C4 +6–16%/C8 +7–18% → +20% 需长线。
- **代码资产（Round-10，随本轮入库）**：`patches/apply_q4_qsa_route_a_host_v3.py`（routeA v3；li `4a513539`/ia `5482b68f`）、`patches/apply_q4_hc_bs4_gemv.py` + `assets/hc_bs4/{hc_bs4_custom.py 00e0b84f, hc_bs4_ops.so 175cd303}`（HC_BS4 + c1 up-tune）、`patches/apply_q4_hc_glue_opt.py`（HC glue v2 → hc.py `93c059ea`）、`patches/apply_q4_gdn_norm_tpt2.py` + `assets/gdn_norm_custom/gdn_norm_ops_tpt2.so`（GDN norm tpT2；源见 `assets/src/gdn_norm_ext/gdn_norm_launch.cpp` tpT auto 行）、`patches/apply_q4_dva_gather_v3.py`（DVA gather v3 csrc-only）、`patches/apply_q4_qsa_s1_rightsize.py`（Round-9 S1 池右尺寸）。apply 顺序建议：S1 → routeA v3 → HC_BS4 → HC glue v2 → GDN norm tpT2 → gather v3（各脚本自带 `--status/--revert`，逐项可回退）。
- **gate 109/110 双 ALL_OK**；108 只读；110/109 owner=infra2。


## 3.15 第十轮（Round-11）—— 吞吐第二波：M5（MoE GMM1-TL）+ M6（RG gate/proj rows17–64）+ #27093（TTFT 8K −15%）+ up-tune 中性（2026-12-21 19:1x 收口）

- **终态**：**110=`1bbb3f48`**（plugin `be5ca6dc`/li `4a513539`/ia `5482b68f`/hyper `b2df6f69`/hc.py `93c059ea`/gdn so `3e0cc447`/gather `7d94672f`/rms `4e15cd5e`+qsa `2f59b3c4`〔+boot hook `31e016a4`〕/M6 `rg_shared_custom.py fc03f1ef`+`hc_sm_gemm_ops.so`/`hc_bs4_ops.so` `a165dd20`〔superset〕/up-tune `hc_bs4_custom.py 00e0b84f`/M5 `apply_q4_moe_gmm1_tl.py d631381f`+`libtl_proto.so f889c7c3`；env `GDN_NORM_CUSTOM=1`+`Q4_QSA_ROUTE_A_HOST=1`+`Q4_HC_BS4=1`+`Q4_QSA_S1_RIGHTSIZE=1`；KV 5,639,008/7502；CPU 4,730/3,620,266；总 9,259,274）；**109=`0c8fe17d`**（同栈；plugin `92fe0e8e`；env `ROUTE_A=1`+`GDN_NORM_CUSTOM=1`+`COMPRESS_FAST=0` override；KV 5,639,008/7502；CPU 2,413,255）。**双机 gate ALL_OK**。
- **KEEP**：
  * **M5（MoE GMM1 → `GroupedMatmulSwigluQuantWeightNzTensorList`，每专家 W13 lists；env `Q4_MOE_GMM1_TENSOR_LIST=1`；`w8a8_dynamic.py` 补丁 + `libtl_proto.so`；GMM2 不变）**：**110 c4 624.1/624.4（mean 624.2）/ c8 1013.1/1016.2（mean 1014.7）；109 c4 625.2/633.0 / c8 1028.5/1012.5**；code-only 中位 110 [222.5,222.3,223.1]/109 [224.3,234.3,230.0]；bench r2–r8 中位 110 216.4/109 229.1；GSM50 49/50·GSM100 98/100（110）/48/50·97/100（109）；needle/safety 8/8/verify ALL_OK。
  * **M6（RG gate/proj catlass rows 17–64；`hc_sm_gemm_mt` M-tile32）**：`rg_shared_custom.py fc03f1ef` + `hc_sm_gemm_ops.so`/`hc_bs4_ops.so a165dd20`（**两 SO 统一 superset**）；108 bit-exact eq=True + graph replay eq；`proj active rows=32`；**c4/c8 decode_step −0.23/−0.29ms**（110 probe c8 26.68/c4 22.34；109 26.75/22.46）。
  * **#27093（单子项 `qsa_rmsnorm_mrope` persistent 2D-tiled；rows-gate `num_reqs≥2 & rows≥64`；旧 kernel fallback）**：rms `4e15cd5e`/qsa `2f59b3c4`；**boot hook `31e016a4`**（P1b `_restore()` 重置 qsa.py→每次 boot 自动补齐；apply v2 `5c3f8da0` 两阶段原子；`--status` applied=True/rms_patched=True/qsa_patched=True）；**TTFT 8K（8216 tok）0.8885s（−15% vs 基线）**；TTFT 44 0.3129/2K 0.5835/131K 10.7437；bit-exact 全 True（108 rows 1–8192）。
  * **up-tune（`hc_bs4_custom.py 00e0b84f`；rows≤32 up kernel bdim20）**：实测**中性**（保留）。
- **判负/回退**：**M1 事故**（110 start `893b288b`：GSM50 0/50、GSM100 0/100、needle FAIL、safety 0/8→revert；M1 暂停）；**LIv2 短折叠 3 件套**（needle 131K FAIL：chunked prefill 下 `seq_lens_cpu` chunk 级 128–1056 ≪ 2051→gate 判 short→短折叠在 L=131058〔compressed 32764 groups > block_topk 512〕误开→identity groups 取 [0..511] 非 topk→FAIL；回退 110 `41926def`/hint hook 删；**不重排**；修法：hint 总长上界/可见压缩组数≤512+长 ctx 拒绝/108 chunked prefill 长 ctx+实机 needle+gated 日志）；**retention v2**（hook 早退后/async load-hit 不覆盖）；**M6 首版 fallback**（aiv_probe 模块名碰撞→统一 superset 修复后 KEEP）；**#25143**（本窗 no-op：SP-only→fuse_gate_add=False；适配版后置）；**A4**（neutral→DVA host 线关闭）；**c1-int8**（冷测 int8≈bf16→撤销）。
- **教训**：Dynamo 侧信道（opaque custom-op Python vs Dynamo traced reader；模块级 env/`__import__("os")` 门控）；**aiv_probe 模块名碰撞**（`spec_from_file_location` 同名返回先加载模块→统一 same SO/superset）；**P1b 重置→boot hook**（`apply_p1b_v034.py` `_restore()` 重置 qsa.py）；**chunk 级 seq_lens→needle 131K**（gate 必须总长上界 + 压缩组数≤512）；M5 需 vendor op_proto InferShape（`libtl_proto.so`）。
- **未达**：**C1 250 未达**（109 224–234/110 222–223）；**C4/C8 +20% 未达**（c4 624–633 / c8 1013–1029）→ Round-12：CJ-3、MoE 行税残余（GMM2/GMM1 后续）、#25143 适配版、短折叠修复版、#24626 pair、lean/扫参、HC 残余、AL/spec。
- **代码资产（Round-11，随本轮入库）**：`patches/apply_q4_qsa_27093_rmsnorm_gate.py`（`5c3f8da0`；rms `4e15cd5e`/qsa `2f59b3c4`）、`patches/apply_q4_qsa_27093_boot_hook.py`（`31e016a4`）、`patches/apply_q4_moe_gmm1_tl.py`（`d631381f`）+ `assets/moe_gmm1_tl/libtl_proto.so`（`f889c7c3`）、`assets/hc_bs4/{hc_bs4_ops.so a165dd20, hc_bs4_custom.py 00e0b84f}`、`assets/rg_shared_custom/{hc_sm_gemm_ops.so a165dd20, rg_shared_custom.py fc03f1ef}`。apply 顺序建议：#27093（hook `--apply`）→ M6 覆盖 2 SO/py → M5 apply（`Q4_MOE_GMM1_TENSOR_LIST=1`）。


## 3.16 第十一轮（Round-12）—— 夜间复审：TP2 翻案 KEEP + compress MIN_ROWS=24（三机）+ pair + HC R12；host 归因 P0-0；三机终态 110 `896cee61` / 109 `aa9e0ecd` / 108 `e68ed359`（2026-12-22 10:00 收口）

- **改进点**：对历史判负项做复审（`gdnqsa/ROUND12_NEGATIVE_REVISIT.md`，翻案 TP2）+ 新增 compress（三机）/pair/HC R12 + host 侧归因（P0-0）。
- **三机终态（gate ALL_OK）**：**110=`896cee61`**（TP2 + compress + pair + HC R12 + M5 + M6 + #27093 + up-tune）；**109=`aa9e0ecd`**（TP2 + pair + compress + HC R12 + M5 + M6 + #27093；plugin `22717175`/gbsa `6bd7d955`；qsa `4572ae8f`/hw `a993031f`）；**108=`e68ed359`**（110 栈 clone；plugin `6da751ef`；envsha `933adf16`）。
- **KEEP（Round-12 夜）**：
  * **TP2（#25143 gate_add 适配版；复审翻案 KEEP）**：apply `16c219e9`；SE `8a8cdbec`/FM `84ab0962`/register `f867dada`/w4a8 `24fb65b9`/moe `b7427640`。110 A-B-A 反漂移：A1 base med [223.8,221.3,217.8]/probe 16.40·22.40·26.78/conc c4 613.7·619.3、c8 991.3·1017.8；**B TP2 med [221.5,222.5,222.0]（+0.6%）/probe 16.28·21.93·26.42（Δ c1 −0.12/c4 −0.52/c8 −0.39ms）/conc c4 634.4·631.4（+2.4%）、c8 1055.5·1046.9（+4.3%）**；A2 base≈A1；GSM 100%·98/100/needle/safety/verify ✓；三机同步 gate ALL_OK。
  * **compress MIN_ROWS=24（三机）**：110/108 apply `4856225a`；109 apply `5b3c0f25`（qsa `4572ae8f`/hw `a993031f`/mock `bff5a4ce`）。108 probe **c4 22.44→21.77（−0.67）/c8 26.59→26.27（−0.32）**/c1 +0.30 噪声；code-only 224.0/222.9≈base；110 probe c8 −0.42（vs TP2）；**109 probe c1 15.71（−0.57）/c4 21.90（−0.56）/c8 26.36（−0.39）**；GSM 49–50/50·97–98/100；三机 gate ALL_OK。
  * **pair（#24626/#26204；110 KEEP + 109 sync）**：apply `877a1288`；110 plugin `eaba210b`/gbsa `6bd7d955`（env `META_CACHE=1+SPARSE_GEN=1`）；109 plugin `22717175`/gbsa `6bd7d955`；110 TTFT 512 0.2879/2K **0.4600（−21%）**/8K 0.8581（−3.4%）/131K 10.6312（−1.0%）；C1 222.5/217.2 不劣化；GSM 49/50·98/100；109 bench **234.8（+2.7% vs base 228.7）**、c4 618.45/c8 1043.35、GSM50 50/50。
  * **HC R12（glue v3 rp3 + up mt48 + shared-down MT）**：apply `apply_q4_hc_glue_v3.py` `9fff7a09` → hc.py `47aadee9`；hc_bs4_custom.py `650e29d3`；rg_shared_custom.py `5bd7ba7d`；SO `195077d2`（superset：M6+up_mt48+sm_mt48）。smoke shared-down/proj/mt up active ✓；**110 c8 1038.9（+2.4%）/109 1047.05（+2.6%）**；probe c4 −0.41/−0.39ms、c8 −0.14/−0.12ms；C1 ≈base；GSM 49/50·98–99/100；needle/safety/verify ✓；三机同步。
  * 沿用 R11：#27093 rmsnorm（TTFT 8K 0.8885s −15%）、M6（c4/c8 decode −0.23/−0.29ms）、M5（c4 624/c8 1015）、up-tune 中性、R10 栈。
- **判负/归档（Round-12）**：**CJ-3**（110 `8adda851`：C1 −2.9%；c4 554.95 −11.1%/c8 900.2 −11.3%；prefill_s 1.771/5.374；净=CJ-3−q4-shared-fused；**+`Q4_MOE_ROUTER_GATEUP=0` 亦否**）；**短折叠**（v2 hint None→no-op；v3 needle 131K ×2 FAIL；**R1 PASS/R2 FAIL（engaged rows=44×3）/R3〔env `Q4_QSA_LI_SHORT_FAST=0`〕PASS/R4 engaged rows=8/64/66/72/80/84/90/96+gate skip 4096…+hint rows=4096 total_ub=128 → capture-frozen 证实、状态污染排除；收尾 li `4a513539`/ia `5482b68f`/qi `10b2d686`**〔NPUGraph decode capture 冻结 host Python gate→长 ctx replay→short kernel device pos 131057→identity groups 0..511〕→ 归档/device 动态重设计长线）；**TP-partial 旧版**（SP bug/SEDP no-op/TP1 慢；SP 108 乱值=窗口 restart 干扰〔container exit 0/oom false〕；TP2 翻案 KEEP）；**M1**（GSM50 0/50、needle FAIL、safety 0/8→Dynamo 侧信道）；**C-only**（108 determinism identical=False len 143/119；110 c1 +0.26/c4 −0.23/c8 −0.08 混合；revert）/**A**（归档待重设计）；**lean-64**（neutral：probe c1 16.74/c4 22.73 慢；conc c8 1067/1053；GSM 48/50）；**dense fusion**（bit-eq ✓ 但 vis≥556 全面慢；单 kernel 丢 split-KV）；**A4**（neutral→DVA host 线关闭）；**CJ-5**（NO-GO 维持）；**gather v4**（~0）；**retention v2b**（reload-only 低优）；**straggler**（不立项：compute 均衡 ±1.3%/±0.5%；差异全在 comm/wait；与多 rank comm skew 一致）；**HC R14**（int8 tiling 否证关账〔cold 18.64 vs 17.0 −1.6µs/b+dequant 净负〕；AscendC 原型慢于 Triton〔cn +25–40%/silu +15–100%/gm +1.7/+2.0〕；**AIV cn2 1h gate FAIL**〔rows6 6.01→8.28/rows24 8.02→10.56/rows48 10.81→15.42〔+4.61；rel 2e-7〕；bdim 20/40 更差〕→ **② 关闭/headroom 关闭**；MT-split 不采纳；combine·gm·silu 已最优）；**R13-E**（110 ABAB：c1 16.54/16.44/16.21 +0.07 噪声；c4 21.56/21.90/22.62 −0.19 漂移 1.06 不显著；c8 26.36/26.26/26.26 −0.05；code-only 220.6/222.0/219.6 → neutral；不 keep/revert 回 R12 终态；教训：GEMV tiling 一律冷测）；**#27093 全量**（P2）；**AL K5→K4**（更正：MoE 仅 −0.055–0.06ms/步 +0.35%；前版 −0.6ms/+3.5% 作废〔固定项 3.154ms/步摊行误估〕）。
- **host 归因 P0-0（108 诊断窗 r7 c1×2 / 8 workers / steady 200–250 步）**：**sample_tokens ≈5.5–6.5ms/步 ≈ phase exec 10.8 + sample 5.8 ≈ 16.6 ≈ wall 19.4 的 86%（host 接近关键路径）**；**sample 2.2–2.7**：compute_logits 0.75–0.95、**Rejection 1.26–1.50**（verify_chunks 0.88–1.03 = _verify〔rejection_sample 0.56–0.75 = 6 launch+~12 new_empty〕+余 0.24）、Sampler 0.01–0.02、apply_sampling_params 0.03–0.04、prompt_lp 0.03–0.04；**spec.propose 1.9–2.3 = run_fullgraph×2 0.90–1.10（graph manager build/resolve/update，最大单项）+ copy_request 0.20–0.25 + prepare_prefill 0.13–0.16 + _prefill 0.07–0.18 + dispatch_cg 0.04**；`_build_drafter_attn_metadata` = 0.00（撤销前版）；AsyncOutput.__init__ 0.21–0.27；async_copy_to_np 0.12–0.17；kv post_forward 0.03–0.04（非 heavy）；finalize 0.02–0.03；**AsyncOutput.get_output 14–29ms/步 = copy_event.synchronize（含 device compute ~18.5ms；非纯 host）**；候选：v5 run_fullgraph 缓存 / Rejection fuse / compute_logits v5 / AsyncOutput D2H sync。
- **trace 基线（110 `896cee61` c1/c8 + 109 `0c8fe17d` c1/c8；profile_prefix 被忽略→两 session 同名 `code_c1_…`；110 dir1 `…144043761…`=c1〔7.32s/69.9；device 6726.8ms〕/dir2 `…144055160…`=c8〔12.08s/339.1；device 9025.3ms〕）**：**M5 TensorList ✓**（`aclnnGroupedMatmulSwigluQuantWeightNzTensorList` c1 5400×169.3ms=40×/步、c8 5920×299.1；GMM2 单 tensor；旧 op 不在 top）；**pair/USG ✓**（`aclnnUnionSparseGen` 11× 738µs）；**DVA v3 ✓**（gather c1 0.321 vs R8 0.45 −29%；dense 0.298 vs 0.34 −12%）；c1 device 分项：COMM 17.96（36%）/M5TL 1.254/GMM2 0.849/HC 3.78/MatMulV2 1.234/gather 0.321/dense 0.298/gate_mul 0.151/Add 0.208/Axpy 0.109/routing 0.572/LIv2 0.485/gdn 0.400/compress 0.262；**comm=skew/profile 伪影 → 勿立项**（Idle=Elapse、transit=0、Transit Size=0；**多 rank 同 count 但各 rank 总时长 1094.5–2421.2ms〔c1〕/1259.2–2790.0ms〔c8〕，big 184–318/249–400 → 2.2–2.4× 波动**；profile c1 49.83ms/step vs 正常 16.51ms ≈3× 膨胀）；`HcclAllreduce` 2/步（operator_details host 级）保留观察。
- **缺口**：C1 110 ~221–222 / 109 ~230 → 250（+12–13% / +7–12%）；c4 110 633 / 109 618 → 676/705（+7% / +14%）；c8 110 1051 / 109 1043 → 1125/1163（+7% / +12%）；**+20% 需长线**。
- **batch-sharded sampling → 首测未兑现归档（08:1x）**：skip_gather 生效（省 all-gather 0.4–0.5ms）但 **NPU 无 pynccl → all_to_all_vocab_shards 走 torch.distributed HCCL ≈ all_gather 快路 → 抵消（净 c1/c4≈0）**；c1 num_reqs=1 → owner rank 全量 1 req（Rejection 1.3ms 无 1/8 分摊）；c8 1/8 分摊 −0.2ms 被 all-to-all 抵消 → C1 +7–10% 预期不成立 → 归档（apply `f31fc681` 资产保留；不入库）；数值等价/GSM 50/50·97/100/needle/safety/verify ✓；教训：按 c1 单请求无 sharding 分摊折算 + 先核替代通信原语成本。
- **Round-13 下一步**：**v5 已解释：run_fullgraph 0.96–1.21ms/步（2 calls）=`_graph_replay` 0.75–0.98（2×ACL replay host launch + update_full_graph_params，固有/语义必需）+ build 0.15–0.17 → build/resolve 缓存候选撤销（上限 0.08–0.15ms/步）**；Rejection verify 融合/减 launch（1.27–1.54；A-v2 安全子集 0.05–0.12 低优）；**compute_logits 0.75–0.98（下一主攻；`lmhead_tp_enable`≈0 疑 False、`lmhead_tp_pad_rows` 未调用 → `hidden_states[logits_indices]` gather + `model_state.compute_sample_logits`；待 v5b/静态拆）**；**AL/spec K4/K6 probe**（K4 净 step 估 −0.45~−1.0ms〔−2.8~−3.8%〕；tok_per_step ≥K5×0.99 且 step −2.5–3.5% → C1 +2.5–3%；成本模型 spec.propose ~0.4ms/draft token、verify 行税 0.0554ms/T-row）；GDN recurrent 重写（c8 −0.3–0.6ms/+1.1–2.2%）；~~HC AscendC cn/gm~~（AIV cn2 1h gate FAIL→② 关闭/headroom 关闭）；#27093 子项（pack/GBSA prep/HC combine）；pair multi-req（proto PASS；TTFT 1–2% 上限低优）；retention v2b；短折叠 device 动态重设计；②d host-tiling override；M4 长线。
- **代码资产（Round-12，随本轮入库）**：`patches/apply_q4_gate_add_25143_tp2.py`（`16c219e9`）+ TP2 源补丁（shared_experts `8a8cdbec`/fused_moe `84ab0962`/register `f867dada`/w4a8 `24fb65b9`/moe_gate_add `b7427640`）；`patches/apply_q4_qsa_27093_compress.py`（`4856225a`）与 `apply_q4_qsa_27093_compress_109.py`（`5b3c0f25`）+ qsa/hw 资产（qsa_compress_110/109、hw_compress_110）；`patches/apply_q4_dva_union_meta_reuse.py`（`877a1288`）+ pair 资产（plugin `eaba210b`/`22717175`、gbsa_union `6bd7d955`）；`patches/apply_q4_hc_glue_v3.py`（`9fff7a09`）+ assets `hc_bs4/hc_bs4_custom.py 650e29d3`、`hc_bs4/hc_bs4_ops.so 195077d2`、`rg_shared_custom/rg_shared_custom.py 5bd7ba7d`、`rg_shared_custom/hc_sm_gemm_ops.so 195077d2`。apply 顺序：TP2 → compress（110/108 版 / 109 版）→ pair → HC R12（覆盖 SO/py + hc.py apply）→ 门禁。详见 `prof/ROUND12_CODE_ASSETS.md`。
- **教训**：A-B-A 反漂移是翻案标准（TP2）；SP 乱值=窗口编排 restart/stop 干扰（非 hook/图崩溃）；NPUGraph decode capture 冻结 host Python gate；GEMV tiling 一律冷测；comm 36%=skew；多 rank export 才可信；profile 3× 膨胀；同窗 base 必须；host 归因压到 phase/per-op；`_build_drafter_attn_metadata` 前版高估；Dynamo 侧信道；aiv_probe 同名；P1b 重置→boot hook。
- **gate 三机 ALL_OK**；**gate 终核 0632：110/109/108 三段完整 FAIL 0 全 ALL_OK（权威终核；0608/0624 作废；三机 runner `6da751ef`；110/108 qsa `ed2f2fbc`/plugin `eaba210b`；109 qsa `4572ae8f`/plugin `22717175`；DVA so `f22e3ed9`/hc_bs4_ops `195077d2`/hc_bs4_custom `650e29d3`/hc.py `47aadee9`/hyper `b2df6f69`/hw `a993031f` 全核 ✓）**；108/110/109 owner=infra2。


## 3.17 第十二轮（Round-13；长线攻坚中）—— 首 KEEP：A1-graph v3（lm_head compute_logits 入 ACLGraph，仅 rows=6〔c1〕图；三机同步）

- **改进点**：长线收益攻坚——目标 C1 250 / C4·C8 +20%；投入难点/耗时点（host 采样路径、GDN/HC 重写、MoE 深水、short-fold device 动态）；无预算上限/不设窗上限（多日亦可）。
- **A1-graph v3 = Round-13 首个 KEEP（三机）**：**lm_head `compute_logits` 入 ACLGraph**——仅 rows=6（c1）单桶图 + 启动期预捕（pre-captured rows=6 ×8）+ 运行期不 capture + 失败缓存；c4/c8（rows≠6，含 conc c1 2req=12 / prefill 1–7 / c4-c8 12..48）→ eager fallback（回 base 零开销）。
  * **资产**：`patches/apply_q4_lmhead_graph_v3.py`（**`fd8d8506`**；`default.py` `b14110bf`→**`389007cf`** + start 加 `export Q4_LMHEAD_GRAPH=1`；mock `1cb89c36`）；`assets/a1_lmhead_graph/{default.py 389007cf, lmhead_graph_mock_v3_108.py 1cb89c36, start_env.sh}`。
  * **新三机终态**：**110 `e4440406`**（`Q4_LMHEAD_GRAPH=1`）/ **109 `4edd8009`** / **108 `4e43a60c`**；三机 default.py `389007cf`；model.env 不变（`d2c5f174`/`f03f3e74`/`933adf16`）；**gate `gate_r13_a1graph_v3_1109.txt`（272 行 FAIL 0 三段 ALL_OK）**；runner `6da751ef`。
  * **数据**：**108** probe c1 15.91/15.94（base 16.71 → **−0.77~−0.80ms**）/r7 15.80·15.87/code-only 224.7·227.4（**+3–4%**）/c4·c8 中性；**110** probe c1 15.84（base 16.37 → **−0.53ms**）/r7 15.71·15.75/code-only 224.2·238.6（**+5–8%**）/c4 22.34·c8 26.36（噪声）；**109** probe c1 15.92（base 15.82 ≈）/r7 15.75·15.79/c4 21.84/c8 26.40；三机 GSM50 48–50/50、GSM100 97–99/100、needle PASS、safety 8/8、verify ALL_OK、KV 5,639,008/7502、pre-captured ×8、errors 0、soak 稳。
  * **根因教训（v1/v2→v3）**：v1/v2 运行期 capture 新桶（10 桶 > MAX_BUCKETS=8）→ thrash 重捕×7–8 → ExpandableSegment OOM×8 + capture 期 device sync EI1016×16 → FALLBACK err；**v3 仅 rows=6 单桶预捕+运行期不 capture → 消除**。
- **Round-13 候选（进行中；详见 `prof/ROUND13_CANDIDATES.md`/`ROUND13_LONGLINE_PLAN.md`/`ROUND13_REPORT.md`）**：A host 路径（A1-graph v3 KEEP；A4-wrapper〔wait_stream/current_stream 110µs×2 缓存或去；torch.full 缓存；contexts 精简；desc 缓存；v6 探针〕、A3-launch、A2 W8A16、A-v2 低优）；E 短折叠 D1 双桶图（v1 bucket=1 未生效判负待修；v2 `01e5d9af` 待 108）；M4' v1 判负→v2 判正 KEEP（v2b apply `aece5161`；td/se/m4 `30240e3c`/`a1bb6d7e`/`2531486a`；fused trace ✓）；MegaMoe（C4-0；**EP8 8 卡重测仍否/归档**：`d18e642d` EP8 micro〔ep8/256/local32/topk8/W8A8/512/auto 32768；ccl_buffer≈149MB；out finite graph OK〕graph µs/call **T6 267.0/T24 289.8/T48 321.0**〔8 rank ±5µs；EP2 312/396/542→EP8 −14~−41%，代表性成立〕vs routed 93/163 → **慢 2.9×/2.0×**；mega 成本 c1 11.86/c8 14.25ms/步 vs 被替代 2.83/4.55 → **net +9.0/+9.7ms/步更差**；根因 op fixed≈258µs/call）; B GDN recurrent RS=32 重写（`GDN_RECURR_REWRITE_PLAN_R13.md afb0a6c0`）；D HC cn3/gm v3；G1 distributed greedy verify（staged `842191ee`/`5b885dba`；备份）；G-cheap 关闭；exec-probe v7 `8e55d3b3`；AL K4/K5/K6 判负（K5 保留）。
- **已否/关闭（R13）**：batch-sharded sampling（首测未兑现）、pack（micro 归档）、AL K4/K6、G-cheap（A/B/next-token 全关）、CJ-5 real-shape NO-GO 实证、HC R14 int8/AIV cn2 FAIL→② 关闭、CJ-3、短折叠 v3 capture-frozen 等（R12 已关档不重开）。
- **缺口（A1-graph v3 后）**：C1 110 ~224–231（probe 15.84）、109 ~230（probe 15.92）→ 250；c4 110 632.9/109 618→676/705；c8 110 1051/109 1043→1125/1163；**主攻 A 其余（A4-wrapper/A3/A2/A5）+ E + B/C/D + G1**。

- **运行日志静默（quiet logs）**：非 debug 态关闭自定义 `[q4-*]` 调试打印、仅保留原生 vllm/vllm-ascend 日志——`patches/apply_q4_quiet_logs.py`（`91af4fe7`；`--apply/--revert/--status`）安装 site-packages `sitecustomize.py`，过滤首参以 `[q4-` 开头的 `print()` **及 msg 以 `[q4-` 开头的 logger 记录**；**`Q4_DEBUG_LOG=1`（true/on/yes）恢复自定义日志**；`--status` 类探测输出不受影响（verify_state OK）；三机已应用（E v3 三机 KEEP 终态直接带上）；`gate_check.sh` 已加 quiet-log 检查（测试窗需抓 `[q4-...]` 记录时临时 `export Q4_DEBUG_LOG=1`）。


## 3.18 第十二轮（Round-13；长线攻坚中）—— 第二个 KEEP：R13-E v3（short-fold 双桶图 D1）+ quiet logs；三机终态（gate `gate_r13_ev3_1301.txt` FAIL 0 三段 ALL_OK）

- **R13-E v3 = Round-13 第二个 KEEP（三机）**：**short-fold 双桶图 D1**——仅 FULL、num_tokens∈{6,24,48} 且 `max(seq_lens_cpu_upper_bound)≤2051` 用 bucket=1（短折叠 kernel）；c4/c8 与 draft/spec/长 ctx → bucket=0（CANN 路径）。
  * **演进/根因**：v1（batch-desc bucket + `_EXTRA_CTX`）→ vllm `TorchCompileWithNoGuardsWrapper`（fullgraph/dynamic=False/skip-all-guards）→ host bucket 不进守卫 → bucket1 复用 bucket0 FX；v2（qsa_select 改 opaque custom op）→ dispatch bucket=1 ✓/impl capture ✓ 但 `_EXTRA_CTX = _ExtraForwardContextProxy` 白名单拒 `q4_short_bucket`（AttributeError 被吞→li 读 0）→ gate 恒 False；**v3**：`ForwardContext.additional_kwargs["q4_short_bucket"]=desc.bucket`（capture 的 `with set_forward_context` 内设；li 读）→ **engaged ✓**。
  * **资产**：`patches/apply_q4_qsa_r13_short_bucket_v3.py`（**`ff4cbb1b`**；`cudagraph_utils.py` `e2f3ad9e`→**`cbbacea8`**；`model_runner.py` `25d555c2`→**`4c43a390`**；`lightning_indexer.py` `4a513539`→**`7c98a41b`**）；mock `84b0bc00`；`assets/r13e_short_bucket/{cudagraph_utils.py, model_runner.py, lightning_indexer.py, r13_short_bucket_mock_108_v3.py}`。
  * **新三机终态**：**110 `e4440406`** / **109 `4edd8009`** / **108 `4e43a60c`**（三机同 4b）；三机 cu `cbbacea8` / mr `4c43a390` / li `7c98a41b` + default.py `389007cf` + `Q4_LMHEAD_GRAPH=1` + **quiet logs QCV=1**；model.env 不变（`d2c5f174`/`f03f3e74`/`933adf16`）；**gate `gate_r13_ev3_1301.txt`（281 行 FAIL 0 三段 ALL_OK）**。
  * **数据**：engaged rows=48/24/6（bucket=1 short；block_topk=512）×24 行；dispatch bucket=1 8542 行；GC gate skip bucket=False；GSM50 50/50·49–50/needle/verify/KV 7502 ✓；**108** probe c1 15.78（base 15.91 → −0.13~−0.15ms）/c4≈/c8≈；code-only +1.2%；**110** c1 15.73（15.84→−0.11）/r7 avg 15.55；code-only ≈+1.2%；**109** c1 15.38（15.92→−0.54）/c4 21.62（−0.22）/c8 25.94（−0.46）→ **C1 小正 / c4-c8 中性偏正 / KEEP 三机**。
- **运行日志静默（quiet logs，随本 base；v2 已三机生效）**：非 debug 态过滤自定义 `[q4-*]` 的 print **与 logger 记录**（v2 增加 Logger.handle 过滤：此前残留的 `[q4-kvoff-c-debug]` WARNING / `[q4-shared-fused]` INFO 亦静默）；`Q4_DEBUG_LOG=1` 临时恢复；`--status` 探测输出不受影响；**三机 v2 已生效、`q4_total=0`（`[q4-` print+logger 全 0）；`gate_r13_quietv2_1340.txt` FAIL 0 三段 ALL_OK（含 `quiet-log sitecustomize (Q4_DEBUG_LOG off)` 校验）**。
- **M4' 三合一（moeopt）→ v1 判负 → v2 服务窗判正 KEEP（三机）**：v1（apply `47072331`）108 首测 c8 +0.40~0.47ms（Triton rows48 慢 ~10µs/call×44 vs CANN）→ revert；micro3（`bf6689f1`）nb_2048 T48 13.73·12.57 vs base 14.81·16.11（≤base）T24 9.23 vs 12.23/T6 8.85 vs 10.83 → 回退非 kernel（集成 overhead）；**v2 服务窗判正**：probe c4 21.25–21.53（−0.59）/c8 26.03–26.18（−0.26）/c1 15.41–15.79（−0.12）；r7 15.87≈；code-only 227.1≈229.5；**v2b（apply `aece5161`；`[M4DIAG]`→`[q4-m4diag]` quiet 合规）三机同步完成 → KEEP**；**fused trace 确证**（108 c4/c8 rank0：`_q4_m4_unperm_gate_kernel` n=6345/6206 dur 71.05/120.77ms ≈44–45/步；`MoeTokenUnpermute` 消失；csv `prof/raw/r13_m4_108/`）；见 §3.19
- **Round-13 其余（进行中）**：A host（A4-wrapper/A3-launch/A2/A-v2；exec-probe v7 `8e55d3b3`；A4 v6 `0d372665`；v7 `8e55d3b3`（win50 边际；旧 f62a7e38/0daa34e7 弃用））；gating Slice micro `71e78bdf`；MegaMoe EP8 8 卡重测仍否/归档（`d18e642d`；graph T6 267.0/T24 289.8/T48 321.0µs/call vs routed 93/163 → 2.9×/2.0×；net +9.0/+9.7ms/步；op fixed≈258µs/call）；G1 distributed greedy verify（`842191ee`/`5b885dba` 备份）；GDN RS=32（`GDN_RECURR_REWRITE_PLAN_R13.md afb0a6c0`）；HC cn3+gm2（`17233511`）；AL K4/K6/G-cheap 关闭；pack/CJ-5/batch-sharded 归档。
- **缺口（R13 两 KEEP 后）**：C1 110 ~224–231（probe 15.73）/109 ~230（probe 15.38）→ 250；c4 110 632.9/109 618→676/705；c8 110 1051/109 1043→1125/1163；主攻 A 其余 + GDN/HC/MoE 深水 + G1。

## 3.19 第十二轮（Round-13；长线攻坚中）—— 第三个 KEEP：M4' v2b（MoE unperm+gate_add 融合 gather）+ fused trace 确证；三机终态（gate `gate_r13_m4v2_1512.txt` 290 行 FAIL 0 三段 ALL_OK）

- **M4' v2b = Round-13 第三个 KEEP（三机）**：**MoE unperm+gate_add 融合 gather**（`_q4_m4_unperm_gate_kernel` 替代 CANN `MoeTokenUnpermute`+gate_add；`Q4_M4_FUSED_GATHER=1`）。
  * **演进**：v1（`47072331`）108 首测 c8 +0.40~0.47ms（Triton rows48 慢 ~10µs/call×44）→ 判负 revert；micro3（`bf6689f1`）nb_2048 无 branch kernel（T48 13.73·12.57 vs base 14.81·16.11 ≤base；T24 9.23 vs 12.23；T6 8.85 vs 10.83）→ 回退非 kernel=集成 overhead；v2（`6e28eace`）108 服务窗判正（probe c4 21.25–21.53 −0.59 / c8 26.03–26.18 −0.26 / c1 15.41–15.79 −0.12；code-only 227.1≈229.5；GSM50 50/50·GSM100 97–98/needle/safety/verify/KV ✓）；**v2b（`aece5161`）**=纯 `[M4DIAG]`→`[q4-m4diag]` quiet 合规（m4 `6a5070ba`→`2531486a`；td/se 不变）。
  * **三机新终态**：**108 `da2a9e90`** / **110 `557d76a6`** / **109 `310fef5a`**；三机 td `30240e3c` / se `a1bb6d7e` / m4 `2531486a` / **model_state `41ef7e4f`（ngram q4 tag-sync）** / default `389007cf` / cu `cbbacea8` / mr `4c43a390` / li `7c98a41b`；env `Q4_LMHEAD_GRAPH=1` + `Q4_M4_FUSED_GATHER=1`；quiet QCV=1（`[q4-]` print+logger=0、`[M4DIAG]`=0、`[ngram-fast]` 旧 tag=0）；**gate `gate_r13_m4v2_1512.txt`（290 行 FAIL 0 三段 ALL_OK）**；GSM50 三机 49/49/49；verify ALL_OK。
  * **资产**：`patches/apply_q4_moe_m4_gather_v2b.py`（**`aece5161`**）；`assets/r13_m4/{token_dispatcher.py 30240e3c, shared_experts.py a1bb6d7e, m4_fused_gather.py 2531486a, model_state.py 41ef7e4f}`。
  * **fused trace 确证（108 c4/c8 rank0；`prof/raw/r13_m4_108/`）**：`_q4_m4_unperm_gate_kernel` c4 n=6345 dur 71.05ms / c8 n=6206 dur 120.77ms（≈44–45/步）；**`MoeTokenUnpermute` 消失** → fused 真执行 ✓。
  * **数据**：108 服务窗 c4 −0.59 / c8 −0.26 / c1 −0.12；GSM50 49/49/49、GSM100、needle/safety/verify/KV ✓。
- **M4DIAG 只有 defer×8 原因**：`_DIAG_PRINTED` single global one-shot 被 defer（prefill rows=16384）先消耗 → fused/fallback print 被抑制（payload 已建；TP-partial 唯一去向=fused；verify/errors 0 + 性能变化与 fused 真执行一致）；v2b 改名 `[q4-m4diag]` 由 quiet v2 过滤；fused 由 trace 确证。
- **下一步**：108 停 qwen4 给 EP8 8 卡 mega micro（~15min；`d18e642d`；端口 30000–30399/MASTER 29771）→ 恢复 base+gate → v7（`8e55d3b3` win50 边际；旧 `f62a7e38`/`0daa34e7` 弃用）→ A4 v6（`0d372665`）→ cn3c+gm2（`17233511`）→ GDN → G1；A1 gating micro（`9c93b5aa`）插空；110/109 新 base 不动。
- **记录更正**：MegaMoe EP2 micro 无代表性（910B4 8 卡 full-mesh；EP2≠EP8）→ 判否撤销、待 EP8 重测（commit `b277b51`）→ **EP8 8 卡重测完成仍否/归档（`d18e642d`；T6 267.0/T24 289.8/T48 321.0µs/call vs routed 93/163 → 2.9×/2.0×；net +9.0/+9.7ms/步；op fixed≈258µs/call）**；M4' 条由「判负归档」更正为「v1 判负→v2 判正 KEEP」。


## 3.20 第十二轮（Round-13；长线攻坚中）—— 第四个 KEEP：G-A（GDN followers 复用）+ TTFT 收益；三机终态（gate `gate_r13_GA_1109.txt` 292 行 FAIL 0）

- **G-A = Round-13 第四个 KEEP（三机）**：**GDN leader/follower metadata reuse**（`_partition_gdn_groups` 误伤：QSA `AscendQSAMetadataBuilder.prepare_step_metadata` 可调用 → GDN followers 恒禁用 → 3 个 GDN 组各 build；修：仅 GDN builder 的 prepare_step_metadata 才禁 reuse → 1 build + 2 update_block_table）。
  * **资产**：`patches/apply_q4_gdn_meta_reuse_guard.py`（**`28c4a883`**；guard `isinstance(AscendGDNAttentionMetadataBuilder)&callable(prepare_step_metadata)`；+followers 一次性 log）；`assets/r13_ga/mamba_hybrid.py`（`ceb0f867`→**`850e4ce4`**）；revert 回 `ceb0f867`。
  * **三机终态（starts 不变）**：**108 `da2a9e90` / 110 `557d76a6` / 109 `310fef5a`**；**三机 mamba_hybrid `850e4ce4`** + td `30240e3c`/se `a1bb6d7e`/m4 `2531486a`/model_state `41ef7e4f`/default `389007cf`/cu `cbbacea8`/mr `4c43a390`/li `7c98a41b`；env `Q4_LMHEAD_GRAPH=1`+`Q4_M4_FUSED_GATHER=1`；quiet QCV=1；**gate `gate_r13_GA_1109.txt`（292 行 FAIL 0）**；GSM50 48/48（110/109）·108 49/50。
  * **数据（v8d2 G-A parse；108）**：GDN **0.47–0.54ms（−0.65–0.70）**；mcs 0.20–0.27；lk 0.06；ubt 0.13 + GDNB.ubt 0.08；part_fol=2；cnt 150→50；mBam 3.58–4.13（−0.6–0.9）；probe c1 15.27（−0.5~−0.6 vs base 15.80–15.87）/c4 21.56（−0.3）/c8 26.04（−0.3–0.4）；GSM100 重测 100/100 & 96/100（首窗 94 为 flaky；q24/q37 不复现；12/19/72 base 固有）→ 无 correctness evidence。
  * **TTFT A/B（`hoist_ttft_probe.py` 5 rounds 同窗）**：arm 44 warm 140.6 / 44 cold 139.34 / 1816 cold 373.71（mean 410.99）；base 156.05/154.12/361.97（mean 412.05）→ **TTFT44 −15.4/−14.8ms 显著；1816 cold mean 持平（噪声）**（#25183 同源：短/中 TTFT 显著、长 1816 持平）。
- **#25183 复测口径**：旧 `apply_upstream_25183_gdn_metadata_reuse.py`（v1）不适用/被 G-A 取代，不重放；G-A TTFT A/B 58/59 已测（TTFT44 显著）。
- **下一步**：PLE v3（`7c088273`→short_conv_attn `c0cb0345`；mock `93db0488`）108 首测窗 `108_PLEv3.log` → v8c-fix `58bc6bc9` → A v2 `968aa44c` → v6 → cn3c+gm2 → GDN → A1 gating → G1；110/109 不动。


## 3.21 第十二轮（Round-13；长线攻坚中）—— 第五个 KEEP：PLE v3（PLE fast build ①+②+share-align）；三机终态 v4（gate `gate_r13_PLEv3_1919.txt` 293 行 FAIL 0）

- **PLE v3 = Round-13 第五个 KEEP（三机）**：`PleShortConvAttentionMetadataBuilder.build` 快路——① 跳 `async_tensor_h2d(spec_sequence_masks_cpu)` + FULL-graph `spec_sequence_masks` copy/fill → 共享 device placeholder（非 None）；② `fill_(int(num_spec_decode_tokens))`（替代 0-dim device 标量）；③ `mamba_aligned_state_indices` 属性 → `mamba_hybrid.aligned_builders`（hasattr）自动纳入 PLE → 与 GDN 共享 aligned col0（P-PLE-align）。
  * **资产**：`patches/apply_q4_ple_fast_build.py`（**`7c088273`**；env `Q4_PLE_FAST_BUILD=1` 默认 / 0 回退；`Q4_PLE_SHARE_ALIGN` 1 默认 / 0 回退）；`assets/r13_ple/short_conv_attn.py`（`ef532ce2`→**`c0cb0345`**）；mock `93db0488`。
  * **新终态（v4）**：starts 不变 **108 `da2a9e90` / 110 `557d76a6` / 109 `310fef5a`**；三机 **mamba_hybrid `850e4ce4`（G-A）+ short_conv_attn `c0cb0345`（PLE v3）** + td `30240e3c`/se `a1bb6d7e`/m4 `2531486a`/model_state `41ef7e4f`/default `389007cf`/cu `cbbacea8`/mr `4c43a390`/li `7c98a41b`；gate **`gate_r13_PLEv3_1919.txt`（293 行 FAIL 0）**。
  * **数据**：108 首测 GSM50 49/50、needle PASS；**probe×2 c1 15.05/15.10（vs G-A 15.27–15.42 → −0.2~−0.35）、c4 21.41/21.23、c8 25.84/25.63（−0.3~−0.8）、r7 15.03**；GSM100 98/100；safety 8/8；verify ALL_OK；KV ✓；110/109 sync apply verify ALL_OK/GSM50 49/49。
- **说明**：ple ①+② 与 P-PLE-align（③）合并为 v3 单 apply；`Q4_PLE_SHARE_ALIGN=0`/`Q4_PLE_FAST_BUILD=0` 可单变量回退；col0 等价→eq 门禁已过（GSM100/needle/verify）。
- **下一步**：v8c-fix `58bc6bc9` → A v2 `968aa44c` → v6 `0ca4f708` → cn3c+gm2 → GDN 连续窗（B 重写 proto1k→1f→1h→1b→1e→acc→timing）→ A1 gating → G1；110/109 不动。


- **C16 门禁（自 2026-12-22 起，即刻生效）**：每臂必记 `aggregate_tps` / `per_req_tps` / `AL` / `decode_step` / `prefill_s`；判定 **C16 不退化 vs 同窗 base（−1–2% 内）**；gate 文件/gate_check 含 C16 校验行；后续所有 KEEP 的 README §3.x「数据/门禁」须含 C16 数字（三机 KEEP 终态 C16 数字由 infra2 补跑入档）。


## 3.22 第十二轮（Round-13；长线攻坚中）—— 第六个 KEEP：GDN B（proto1k host-tiling auto SO）；三机终态 v5（gate `gate_r13_GDNB_2212.txt` 318 行 FAIL 0）

- **GDN B = Round-13 第六个 KEEP（lead 裁；108 首测正 → 110/109 sync + 三机 gate）**：**GDN recurrent 重写 proto1k + launch auto**——`protoB` = proto1k kernel（RS64+kWin7+全 PIPE_V barrier 去+prep 19 barrier 去+snapshot 提前+R64 token 流水；`gdn_recurr_kernels.cpp` sha `cb25ff59`）+ `gdn_recurr_launch.cpp`（sha `828c4b57`）`avgL>1` auto：headTasks ≤8→chunks=4（c1 不变）/ ≤20→chunks=2（c4）/ ≤40→chunks=1（c8）/ >40→chunks=2（c16/c32；avgL≤1 plain decode 原 fallback 不变）。
  * **资产**：`patches/apply_q4_gdn_recurr_protoB.py`（**`20fb7311`**；base so `70d0a76f`→**`379b888c`**；revert → `70d0a76f`）；`assets/r13_gdnb/gdn_recurr_ops_protoB.so`（**`379b888c`**）；`assets/r13_gdnb/gdn_recurr_launch.cpp`（`828c4b57`）+ `gdn_recurr_kernels.cpp`（`cb25ff59`）。
  * **108 首测（service；base↔arm 同窗；`cannop-gdn/r13/GDN_RECURR_REWRITE_M1_RESULTS_R13.md` §6）**：apply/verify ALL_OK/errors 0/KV 5,639,008·7502/CPU 3,620,266 不变；**C16 五项：agg 1536.2→1571.8（+2.3%）/ per_req 96.0→98.2（+2.3%）/ AL 3.905→3.841（−1.6% 噪声）/ decode_step 34.15→34.25（+0.3% 噪声）/ prefill 8.270→4.303（波动）→ C16 不退化 ✓；ok32=32/32 ✓**；**c4 conc16 decode_step 21.91→21.05（−0.86ms，−3.9%）**/agg 595.0→628.5（+5.6%）；c1 不劣化（conc16 +0.6% 噪声）；c8 中性（−0.6% 噪声）；**GSM50 49/50（q39 固有）；GSM100 99/100（仅 q72 base 固有）；needle PASS；safety 8/8·16/16·32/32·4/4·8/8；verify ALL_OK**。
  * **micro 验证**：acc ALL_BIT_EXACT=1（auto 生效：T48→ch1/T192→ch2 eq）；c16/c32 代理 T96 auto 51.58（−1.3%）/ T192 auto 85.44（−11.5%）；T6_B1 12.34 中性 / T24_B4 19.34（−9%）/ T48 29.56 beats fallback。
  * **三机终态 v5（三机 sync 完成）**：starts 108 `da2a9e90` / 110 `557d76a6` / 109 `310fef5a`；三机 so **`379b888c`**（mamba_hybrid `850e4ce4`、short_conv_attn `c0cb0345`）；**gate `gate_r13_GDNB_2212.txt`（318 行 FAIL 0）**；gate 新增 PLESC + GDNRSO 校验。
- **说明**：C16 门禁（自 2026-12-22 起）已纳入本 KEEP（agg/per_req/AL/decode_step/prefill_s + ok32；C16 不退化 vs 同窗 base）；#25183/GDN host metadata 相关结论见 §3.20。
- **下一步**：cn3e/gm4（hc）→ A1b+A2+ot_gating_v2（moeopt）→ G1 → A4-merge/draft。


## 3.23 第十二轮（Round-13；长线攻坚中）—— 第七个 KEEP：rope fuse v4.1（QSA rope 簇融合）；三机终态 v6（gate `gate_r13_ROPE4_0144.txt` 324 行 FAIL 0）

- **rope fuse v4.1 = Round-13 第七个 KEEP（三机）**：QSA rope 簇（150–180µs/步 device：Mul_Slice 51.7 / Mul 44+24.8 / Sub-Add 25 / Cat 16.9+24.3）→ 1 Triton kernel `_q4_qsa_rope_compute_kernel`（row 256：out[0:32]=x1 cos−x2 sin；[32:64]=x2 cos+x1 sin；[64:256] passthrough；保留 cache gather/mrope merge/reorder；fp32→bf16）。
  * **正确性**：per-op bf16 舍入（`(x*c)`/`(x*s)`/加减各自 `.to(tl.bfloat16)`）+ 显式 store `.to(tl.bfloat16)` → **EQ bitwise 全 True（maxdiff=0）**；T=512 fallback exact；`fused_calls=262 err=None` + `ROPE_EQ_RESULT: ALL_OK`；T≤256 guard（prefill TTFT 不退化；decode/capture rows≤96 fused；dummy T=4096 旧路）；try/except fallback；cos/sin dtype==tensor；env `Q4_QSA_ROPE_FUSE=1/0`。
  * **资产**：`patches/apply_q4_qsa_rope_fuse.py`（**`270ff911`**；boot hook 自动插在 `exec vllm serve` 正前（line 123 hook / 124 exec；所有 qsa hooks 之后）；自动迁移旧 hook；`--revert` 删 hook+还原）；`assets/r13_rope/qsa.py`（`2f59b3c4`→**`d18a5ead`**）；mock `0d118577`。
  * **三机终态 v6**：starts **108 `4931490f` / 110 `67fa0d9c` / 109 `2042028a`**；三机 **qsa.py `d18a5ead`**（其余不变：mh `850e4ce4`/sc `c0cb0345`/td `30240e3c`/se `a1bb6d7e`/m4 `2531486a`/ms `41ef7e4f`/default `389007cf`/cu `cbbacea8`/mr `4c43a390`/li `7c98a41b`/qi `10b2d686`/gdn_recurr `379b888c`）；**gate `gate_r13_ROPE4_0144.txt`（324 行 FAIL 0；三段 ALL_OK；含 EXP_SHA、#27093 qsa `d18a5ead`、rope hook count/line 校验）**。
  * **数据**：108 首测：EQ bitwise 全 True（maxdiff=0）；T=512 fallback exact；fused_calls=262 err=None；ALL_OK；eager old 363.2 vs fused 244.4µs/call；GSM50 50/50；GSM100 98；needle/safety/errors/KV/verify ✓；**probe c1 15.03/15.06（boot 15.02/14.99；base 15.13/15.11 → −0.05~−0.12）；c4 21.47/21.21；c8 26.05/25.95；c16 1442.4/1481.0；r7 15.05/15.04（−0.06~−0.08）** → 判正 KEEP；110/109 sync：GSM50 49/48；GSM100 96/97；probe 110 c1 15.04/15.06/c16 1420.0/1462.5；109 c1 15.01/14.95/c16 1421.1/1489.2；needle/safety/errors/KV/verify ✓；**C16 gate：108 1504.8 / 110 1501.4 / 109 1499.6 ok32 ≥ floor 1400**。
  * **v1→v3→v4.1 教训**：v1 EQ FAIL = fused kernel 系统性错（① `tl.store(fp32→bf16 ptr)` Ascend triton 隐式 cast 不安全；② fp32 一次舍入 vs torch bf16 逐步舍入 ≤~2 ulp > 1ulp）；v3 per-op bf16 舍入+显式 store → EQ bitwise 过，但 boot hook 在 start.sh L48（P1b 后）被 L49 27093 hook 改写/还原 → QSA_AFTER_BOOT=base（FS≠server）；**v4.1 hook 移到 exec 前（所有 qsa hooks 之后）+ 自动迁移 + eq 前缀 `rope-eq ` 可见（quiet 免疫）** → server 真加载 fused。
- **R13 七 KEEP**：A1-graph v3 / R13-E v3 / M4' v2b / G-A / PLE v3 / GDN B protoB / rope fuse v4.1。
- **下一步**：R13 收口 → 终态汇总（lead）。


## 3.24 第十二轮（Round-13；长线攻坚中）—— 第八个 KEEP：rope-full fusion（QSA rope cache gather+mrope merge 单 kernel）；三机终态 v7（gate `gate_r13_ROPE_FULL_0305.txt` 336 行 FAIL 0）

- **rope-full fusion = Round-13 第八个 KEEP（三机）**：QSA Index/IndexCheck 簇（rope cache gather + mrope merge 45.9µs）→ 1 Triton kernel `_q4_qsa_rope_full_kernel`（gather+mrope axis 选路+clamp+per-op bf16 舍入+passthrough；fallback 含 rope-fuse）。
  * **正确性**：EQ bitwise 全 True（maxdiff=0/max_ulp=0；rows 1..96/H1-2/1D-3D/interleaved/transposed/clamp/fp32/non-neox/T=512）；`ROPE_FULL_DIAG full_calls=91 full_err=None`；`ROPE_FULL_EQ_RESULT: ALL_OK`；guards neox/bf16/contiguous/T≤256/rotary64；env `Q4_QSA_ROPE_FULL=1/0`。
  * **资产**：`patches/apply_q4_qsa_rope_full.py`（**`cf2b5486`**；qsa.py `d18a5ead`→**`78428db8`**）+ `patches/apply_q4_qsa_rope_fuse.py` 更新（**`42f90e44`** hook v5 序修版；`_hook_on` 若存在 rope-full hook 行→插其前；否则 exec 前；boot 稳定）；`assets/r13_rope_full/{qsa.py 78428db8, r13_qsa_rope_full_mock_108.py 81760ffb, r13_qsa_rope_full_eq_108.py 9c41c878}`。
  * **三机终态 v7**：starts **108 `047d1c91` / 110 `0a1ccf34` / 109 `eb219d42`**；三机 **qsa.py `78428db8`**；rope hook 序 **fuse(123) < full(124) < exec(125)**；rope-fuse apply `42f90e44` / rope-full apply `cf2b5486`；其余不变（mh `850e4ce4`/sc `c0cb0345`/td `30240e3c`/se `a1bb6d7e`/m4 `2531486a`/ms `41ef7e4f`/default `389007cf`/cu `cbbacea8`/mr `4c43a390`/li `7c98a41b`/qi `10b2d686`/gdn_recurr `379b888c`）；**gate `gate_r13_ROPE_FULL_0305.txt`（336 行 FAIL 0；三段 ALL_OK；含 EXP_SHA、qsa `78428db8`、rope-fuse/full apply sha、hook count/line 校验）**。
  * **数据**：108 首测：**QSA_AFTER_BOOT=78428db8**；GSM50 50/50；GSM100 97；needle/safety/errors/KV/verify ✓；**probe c1 15.03/15.03（≈v6）；c4 21.43/21.04（−0.04~−0.17）；c8 25.86/25.74（−0.19~−0.21）；c16 1598.1/1622.7（+7–9% 噪声/正向）；r7 15.03/15.05** → KEEP；110 sync：GSM50 48/GSM100 99/probe c1 15.12–15.10（+0.05 噪声）/c4 21.95–21.04/c8 26.33–25.96/c16 1431.6–1482.8/r7 15.09–15.09；109 sync：GSM50 50/GSM100 98/probe c1 15.22–14.95/c4 21.40–21.13/c8 26.28–25.89/c16 1475.5–1458.0/r7 15.03–15.04；**C16 gate：108 1407.1 / 110 1512.4 / 109 1448.7 ok32 ≥1400（108 prefill 14.0s 噪声）**。
  * **hook 序 v5 教训**：首窗 `QSA_AFTER_BOOT=d18a5ead`（rope-full 未生效）——rope-fuse v4.1 `_hook_on` boot 时把自己从 L123 重插到 exec 前（=full 行之后）→ full→fuse 翻转 → full 先跑在 base 2f59b3c4 上 skipped；修 rope-fuse `_hook_on`（插 rope-full hook 行前）→ fuse(123)<full(124)<exec(125)，重窗成功。
- **R13 八 KEEP**：A1-graph v3 / R13-E v3 / M4' v2b / G-A / PLE v3 / GDN B protoB / rope fuse v4.1 / rope-full fusion。
- **下一步**：Axpy 余簇 P2 待 cannop-qsa；R13 收口/终态汇总（lead）。

## 4. 评测脚本（`scripts/`）
| 脚本 | 用途 |
|---|---|
| `bench.py` | 单流 essay/code/chat（512 tok，temp0，thinking off，r1 丢弃、r2–rN 中位） |
| `bench_conc.py` | 并发 aggregate（c1/c8/c16/c32） |
| `eval_bench.py` | GSM8K / GPQA-Diamond（`--suite gpqa --gpqa-limit 198 --concurrency 8 --thinking 1 --max-tokens 0 --tag ...`；`--max-tokens 0` 表示**不设 token 预算**（payload 给到模型上限）） |
| `gsm8k_smoke.py` | GSM8K 50 题门禁 |
| `smoke_test.py` / `smoke_moe.py` | 1+1 / 红图 / MoE 文本 smoke |
| `longctx_test.py` | 长上下文 needle（按脚本注释） |
| `dva_switch.sh` | 容量态 DVA 档位切换/回滚 helper（参考实现，按实际部署路径调整；依赖上游安装） |
| `apply_dflash2_phase1.py` / `calc_dva_tp8.py` | DVA 补丁编排（DVA→C3 顺序）/ TP8 DVA 容量复算 helper（参考实现） |

数据（需自行下载，放脚本同目录或 `--data` 指定）：
- GSM8K test：<https://huggingface.co/datasets/openai/gsm8k>（`gsm8k_test.jsonl`，1319 题）。
- GPQA-Diamond：<https://huggingface.co/datasets/Idavidrein/gpqa>（`gpqa_diamond.csv`，198 题；需申请访问）。
- 官方 GPQA-Diamond 参照：Qwen4-35B-A3B 官方/EvalScope 口径 ≈ **86.9%**（见 THIRD_PARTY_NOTICES）。

---

## 5. 版本指纹（本次实测）
| 项 | 值 |
|---|---|
| 镜像 | `...:v0.34.0rc1-openeuler`（stock）/ `...:v0.34.0rc1-openeuler-pgo` |
| Python | 3.12.13（PGO lib `python3 -VV` = Oct 31 2026, GCC 11.4.0；lib md5 `33d883bcc7210ea8ca34329f1c2f70f6`） |
| torch / torch_npu | 2.10.0 / 2.10.0.post7 |
| vLLM / vllm-ascend | 0.34.0 / 0.34.0rc1 |
| CANN / HDK | 9.3.0.P257 / 26.2.RC1（driver 26.2.rc1 / firmware 9.2.0.2.200） |
| 模型 | Qwen4-35B-A3B W8A8 ModelSlim + MTP head；`MAX_MODEL_LEN=1048576`、`MAX_NUM_SEQS=32`、`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88` |

---

## 5.1 独立复现记录（110 节点，2026-12-19）

按本指南在**另一台 8×910B4 机器（110）从零独立复现容量态**（2026-12-19 15:34–17:11）：

| 步骤 | 结果 |
|---|---|
| 基础环境（node109 执行） | 停旧容器 5 个 → 传 PGO 镜像（ID `2ec1f220d55e`）→ 拷 deploy/upstream repo → IP/NIC 改 110 → `vm.nr_hugepages=70656` → 首次 boot health 200（~15.5min；KV 1,475,523/1.41×） |
| DVA 安装（dvakv 执行，§3.1 命令） | `/opt/qsa_dva` → `build_kernels.sh ascend910b4`（1m19s）→ `apply_dflash2_phase1.py --ops all`（C3→DVA→C3；markers aux=2/platform=5/cache=2/layernorm=1）→ `install_hooks.py`（skip patches；hooks 2 处、shim 69,960B）→ 清 cache → `docker restart`（不重建）→ health 200 |
| 容量态 | **KV 5,639,008 tokens / 5.378×@1M / 7,502 blocks**（L1 800 + L2 6,702，L1 6.45GiB + L2 16.87GiB/card）；8 rank `offload_init ret=0 reserve 17GiB`；hugepages 70656/Free 1024；**与 109 完全一致** |
| 质量/长上下文 | GSM8K 50/50；smoke PASS；needle 131K 10.42s PASS（109 10.43s）；ERROR/Traceback 0 |
| **踩坑 1（已写入 §1.3）** | 110 模型目录是**旧 MTP shard20**（md5 `5757d6f5…`）→ AL 2.73（109 3.87）→ code 130/chat 115/essay 95；换 12-07 新 MTP 头（md5 `a58fa474…`）后 **AL 3.78、bench code 177.55 / chat 139.95 / essay 95.05 / c8 655.95** → 完全恢复（与 109 184.5/142.3/96.3/669 一致） |
| **踩坑 2** | 期间把 110 HDK 从 25.5.1/7.8.0.6.201 升级到 26.2.RC1/9.2.0.2.200 → warm bench 不变（130.4→130.9）→ **HDK 不是解码慢主因**；旧 HDK 下定容量/质量/长上下文亦完全一致 |
| 复现结论 | **容量态在 110 独立复现成功**（容量/质量/长上下文/吞吐全通过）；关键前置 = 12 补丁 + C19/C20/ssm-bf16 + PGO 镜像 + **新 MTP 头** + DVA 安装（C3 顺序）+ hugepages 70656 |

> 说明：110 的 5 个旧容器（mindie/mindspeed）为复现临时 `docker stop`（`restart policy=no`）；`--recreate`/`docker rm` 会丢容器内 DVA 安装，本指南一律用 `docker restart`。

---

## 6. 已实测否证（不要重复尝试；均为同机单变量 A/B，差于基线）
- `enable_super_kernel=true` / `enable_static_kernel=true`：CANN TBE E89999 / aicore exception（新形状 lazy static 编译崩溃）；repo static 路线（`npugraph_ex=false`+static warmup）在 Qwen4 上 `capture_token` assert / `EZ9999`。
- `enable_fused_mc2=2`（MegaMoe）：−8.9%，且 1M 下 KV OOM。
- `--renderer-num-workers 8`：1032–2716 prefill 0.86–1.04s（基线 0.27–0.30s）；单流持平略负。
- `max_prefill_cudagraph_capture_tokens=8192`：无收益，7738 prefill 0.938（grid4096 fallback 0.74）。
- C21 input_adapter `_rope_buffers` 泄漏修复：无抑制（实测增长是 allocator 高水位，一次性）；C22 `qsa_sigmoid_mul_` 融合：step +0.11ms。
- DFlash2 Phase-1（K7）：AL 3.98 <4.0、step 33.3ms（AL 相近但慢 ~11ms）；KV 仅 36k@32768。
- `weight_nz_mode=2`、`HCCL_ALGO=NHR_V1`、`OMP_PROC_BIND=true`、MTP K7、greedy-verify、`skip-prep-pos`、PLE fast build 等（详见上游/本挣扎记录）。
- 外部 KV 池（AscendStoreConnector）叠加 DVA17：启动断言失败（见 §3.5）。
- **Round-12 否证/headroom**（详见 §3.16）：CJ-3（含 +RG=0）、短折叠（capture-frozen）、TP-partial 旧版（SP/SEDP/TP1）、M1、C-only/A、lean-64、dense fusion、A4、CJ-5、gather v4、retention v2b、straggler、HC R14（int8/AscendC）、R13-E（neutral）、#27093 全量 P2。
- **Round-11 否证/headroom**（详见 §3.15）：M1 事故（gate_add；GSM 0%/needle FAIL）、LIv2 短折叠（needle 131K FAIL→修法后置）、retention v2、M6 首版 fallback（已修）、#25143 暂停（适配后置）、A4（neutral→DVA host 关）、c1-int8（冷测≈bf16→撤销）。
- **Round-9/10 否证/headroom**（详见 §3.13/§3.14）：K1-512、GB34（撤）、H2 1300/1250、H3b/H3c、S1e auto-L1（L1↑ 线关闭）、K5 取消、CJ-8 否、CJ-5 NO-GO、A4（neutral→DVA host 线关闭）、HC combine #22538（headroom）、GDN recurrent tiling 最优、routeA v3 hit-but-small-gain、retention v2b 低优先、#27093 P2、S4a/S4b 不排。
- **Round-7/8 否证/headroom**（详见 §3.10/§3.12）：HC_GEMV int8（v1–v5：NoneType/Dynamo/M-tile=32/fallback 慢/rows6 慢 → headroom）、W8A8-GDN overlay（+1.06–1.66ms 慢）、GMM T1、K6/K7、#24952 P3、D1 dense 胜（CANN c4 −4~−6%/c8 −2~−5%）、LIv2（单流 0%/c8 噪声，headroom）、connector/offload 归因（**ABBA 判无显著回退；−8.8% 疑点收掉**；pin 排除）、A1+A2、A4（噪声）、#26204 pair、#22538（110 无改善）、lean v2、rows-gate、batch 32768/65536、async off。

---

## 7. 后续优化机会点（Round-8 终态后）
- 清单见 [`NEXT-OPPORTUNITIES.md`](NEXT-OPPORTUNITIES.md)（Round-8 更新版）。
- **C-vs-ArmA ABBA 已跑 → 无显著回退**（−8.8% 疑点收掉；详见 §3.12.3）；**扫参已跑全否**（batch 32k/65k、async off → 保持 16384+async on）；**未跑**：`max_num_seqs=16`、`cudagraph sizes bs4/8`、**routeA host**（等 apply sha）；
- **routeA host 微项**（−6–13ms TTFT）；**prefix-retention**（长 ctx/C8）；上游小项 #26047/#25235/#25143/#24626/#26924；#27093 gated（P2）；
- **长线**：MoE 行税（c8 6.72ms/step）、**HC GEMV bs≥4 走 MatMulV2**（trace 实证；M-tile≥32 GEMV 长线）、GDN recurrent 行税、GDN/QSA 重写、v0.35 升级；
- 其它：KV fp8（GBSA dtype 阻塞，需 CANN）、DFlash2、static kernel、GPQA timeout/budget 口径等。

---

## 8. 引用与许可
详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 9. 致谢
- [ShabbyWhineYear/qwen4-ascend-dva-kv](https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv)（Apache-2.0）—— DVA 分层 KV（plugin/AscendC kernels/源补丁）；
- [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2) —— 外部 DRAM KV 池、环境调优等（其外部池与 DVA 实测不兼容，未启用）；
- [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) —— DVA 分层 KV 思路来源；
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) —— DFlash2 草稿模型（实测否证，未启用）；
- [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)、vLLM、vLLM-Ascend、MemFabric、ModelSlim 社区。

> 本文档为社区复现指南，不包含任何真实环境的 IP、口令或凭证（均为示例占位符，见文首「脱敏说明」）。
