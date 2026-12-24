# Qwen4-35B-A3B（W8A8）· 单机 8×Ascend 910B4 32GB · vllm-ascend v0.34.0rc1 —— 容量态复现指南

在 `vllm-ascend v0.34.0rc1`（vLLM 0.34.0）上、**单机 8×Ascend 910B4 32GB（TP8 + EP8）** 拉起
`Qwen4-35B-A3B` W8A8（ModelSlim 量化 + MTP 投机头，1M 上下文）的**容量态**推理方案：

- **容量态 KV**：QSA DVA 分层 KV（L1 HBM BF16 热层 + L2 Host DRAM WHT-4bit 压缩层）+ vLLM 原生 KV offload（L1-only，CPU tier）；
- **源码级优化**：面向 vllm-ascend v0.34.0rc1 的 60+ 补丁与 AscendC / Triton 算子资产（终态 v7）。

> 本指南覆盖：部署步骤（§1–§3）、终态优化栈与补丁（§4）、评测（§5）、否证清单（§6）、TTFT 协议与基线（§7）、
> 版本指纹（§8）。所有命令 / 参数 / 数字均为 8×910B4 真机实测；`<HOST_IP>` 等为占位符。
> **脱敏**：文中 IP（`192.0.2.x`）、网卡名（`eth0`）、主机名均为示例占位符，非真实环境地址。

---

## 0. 结果速览（终态 v7）

硬件：单机 8×Ascend 910B4 32GB（A2），TP8 + EP8，W8A8 + MTP spec5，`MAX_MODEL_LEN=1048576`、`MAX_NUM_SEQS=32`、
`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88`、`--kv-offloading-size 384`、`FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`。

| 指标 | 值 |
|---|---:|
| **KV 容量（tokens / @1M 并发）** | **5,639,008 / 5.378×** |
| **前缀内容容量合计**（+ CPU offload tier） | **9,259,274 tokens（≈8.83×@1M）**；CPU tier 4,730 chunks / 3,620,266 tokens |
| KV blocks | 7,502（L1 HBM 800 + L2 Host DRAM 6,702） |
| decode step（ms） | c1 **15.0–15.1** / c4 21.0–22.0 / c8 25.7–26.3 / c16 33.9–34.8 |
| 投机接受长度 AL | 3.85–3.95（c1/c8/c16）；c4 3.80–3.85 |
| 单流 code-only×8 中位（warm） | **≈ 233–240 tok/s** |
| 并发聚合（c1 / c4 / c8 / c16） | ≈ 236–244 / 589–645 / 946–969 / 1452–1520 tok/s |
| C16 gate（16 并发 × 512 tok，ok32） | **1478–1519 tok/s**（floor 1400） |
| GSM8K 50 / GSM8K-100 | **50/50**；96–100/100 |
| GPQA-Diamond（198，thinking xhigh，无 token 预算，temp=1/top_p=0.95） | **88.55%**（官方 ≈86.9%） |
| needle | 131K / 262K / 920K PASS（920K 命中 L2）；2×920K 并发 PASS；32×131K 并发 PASS |
| TTFT（clean cache 态） | 44 0.155 / 512 0.145 / 1500 0.366 / 2728 0.484 / 7751 0.712 / 11676 0.986 / 29961 2.347 s |

> 口径：`temperature=0`、thinking 关闭、512 token 输出；「decode step」为单流/并发 decode 每步时间（ms）。
> TTFT 口径：clean `model.env` + 清 `torch_compile_cache` 后重启 + settle/warmup + 多轮中位（协议见 §7）。
> **stale compile cache 会显著变慢**（2728 可到 1.2 s）——复现 TTFT 前务必清 cache。

---

## 0.5 一键部署（`deploy.sh`）

```bash
# 容量态：先准备上游 DVA 仓库，再一键起（会设 hugepages、起容器、装 DVA、清 cache、重启、校验）
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git
git -C qwen4-ascend-dva-kv checkout 1df3094b6993
bash deploy.sh --mode capacity --qsa-src ./qwen4-ascend-dva-kv --ip <HOST_IP> --nic <NIC>
```
> 本仓库只保留**容量态**；不存在 speed 模式（`deploy.sh --mode speed` 直接退出）。

它做的事（与 §2/§3 手工步骤等价）：
1. 把 `configs/capacity/` + `patches/*.py` + `scripts/*.py` 拷到 `--deploy-dir`（默认 `/data/qwen4-034-deploy`），替换 `LOCAL_IP` / `NIC_NAME` / `PORT`；
2. 容量态：按 `--dva-gb` 设 `vm.nr_hugepages`（17 → 70656；8 → 33792）并持久化；校验 `--qsa-src`；
3. 起容器（`run_container.sh`；已有容器则 `docker restart`），等 health 200（首次启动编译 custom ops 可达 10–15 分钟）；
4. 容量态：`docker cp` 上游仓库 → `/opt/qsa_dva` → `build_kernels.sh ascend910b4` → `apply_dflash2_phase1.py --ops all`
   （C3→DVA→C3）→ `install_hooks.py`（`QWEN4_QSA_SKIP_FRAMEWORK_PATCHES=1`）；
5. 打印 metrics 校验（`kv_cache_size_tokens` / `kv_cache_max_concurrency` / `num_gpu_blocks` / `mamba_ssm_cache_dtype`）；`--do-smoke` 可加跑 smoke。

常用选项：`--image`、`--model-host`、`--deploy-dir`、`--name`、`--port`、`--dva-gb`、`--hbm-blocks`、`--kv-mode`、`--skip-*` 等（见脚本 `--help`）。

> 注意：DVA 安装是**容器内**操作（`/opt/qsa_dva`、hooks、shim、源补丁都在容器写层）→ 之后一律 `docker restart`，
> **不要 `docker rm` / 重建容器**（重建会丢 DVA 安装）。

---

## 1. 前置条件

### 1.1 硬件 / 宿主
- 单机 **8× Ascend 910B4 32GB**（A2；910B1–B4 家族兼容），SSH root 或等价权限（`docker`、`sysctl`）。
- CPU 192 核、内存 ≥256 GiB（**容量态需 ≥150 GiB 可用大页**，§3.1）、磁盘 ≥100 GiB（镜像 ~24 GB + 权重 76 GB）。

### 1.2 软件镜像
- 基础镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`（国内镜像如 `quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1-openeuler`）。
  - openEuler 24.03 SP4（glibc 2.38）、Python 3.12.13、torch 2.10.0、torch_npu 2.10.0.post7、vLLM 0.34.0、vllm-ascend 0.34.0rc1、CANN 9.3.0.P257。
- 驱动 / 固件（HDK）实测：**26.2.RC1**（driver 26.2.rc1 / firmware 9.2.0.2.200）。
- **PGO 镜像（推荐）**：CPython 3.12.13 以 PGO+LTO 编译后的 `libpython3.12.so.1.0` 覆盖进基础镜像（§2.2），
  做成 `...:v0.34.0rc1-openeuler-pgo`。实测 step −1.78%、TTFT −39~42%。

### 1.3 模型权重（W8A8）
- `Qwen4-35B-A3B` W8A8（ModelSlim 量化，含 MTP 头与 `quant_model_description.json`），挂到容器 `/workspace/Qwen4-35B-A3B-w8a8-mtp`。
- `<MODEL_DIR>` 下应有：`config.json`（`architectures` 含 Qwen4Exp*）、`quant_model_description.json`、20 个权重分片与 MTP 权重。
- **⚠ MTP 头版本（关键）**：`quant_model_weights-00020-of-00020.safetensors` 必须是**新 MTP 头**
  （size 2,045,649,840；sha256 `f33412395477d4a450472434978507ea72a8442197876a739ec6b567b4c4f6b7`）。
  旧 MTP 头（`ee770397…`）会让 AL 掉到 ~2.7（吞吐近腰斩）。核对：
  `sha256sum <model_dir>/quant_model_weights-00020-of-00020.safetensors`。
- 量化配方（msmodelslim 26.1.0 + 自写 Qwen4 adapter）：见 [`quantization/README.md`](quantization/README.md)
  （W8A8_DYNAMIC：act per_token int8 / weight per-channel int8；`qwen4_w8a8.yaml`）。
- 不要把 `GPU_MEM_UTIL` 调到 0.94 之类：KV 池在 `util 0.88` 下已接近满（见 §3、§6）。

### 1.4 部署目录
```
/data/qwen4-034-deploy/            # 宿主部署目录（= 容器 /workspace/deploy）
├── start.sh                       # 见 configs/capacity/start.sh
├── model.env                      # 见 configs/capacity/model.env.example
├── run_container.sh               # 见 configs/capacity/run_container.sh
├── apply_*.py                     # patches/ 的补丁（--apply/--status/--revert，幂等）
├── gdn_recurr_custom/ gdn_norm_custom/ gdn_conv_custom/ hc_catlass/ hc_bs4/ rg_shared_custom/   # assets/（AscendC .so + wrapper）
├── lib/libjemalloc.so.2           # 可选（LD_PRELOAD）
└── cache/                         # 挂到容器 /root/.cache（torch_compile_cache）
```

---

## 2. 基础栈复现（容量态的前置）

### 2.1 拉镜像 / 起容器
```bash
docker pull quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler     # 或用离线镜像 tar

mkdir -p /data/qwen4-034-deploy /data/qwen4-034-deploy/cache /data/qwen4-034-deploy/lib
cp configs/capacity/start.sh configs/capacity/run_container.sh /data/qwen4-034-deploy/
cp configs/capacity/model.env.example /data/qwen4-034-deploy/model.env   # 按本机改 MODEL_PATH / LOCAL_IP / NIC_NAME
cp patches/*.py /data/qwen4-034-deploy/
cp -r assets/* /data/qwen4-034-deploy/                                    # AscendC .so + wrapper
bash /data/qwen4-034-deploy/run_container.sh
```
- `run_container.sh` 关键点：`--privileged`、`--net=host`、`--shm-size=128g`、8×`/dev/davinci$i`、
  映射 `/dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc`、宿主 CANN 驱动/dcmi/npu-smi、权重目录与部署目录、
  `/data/.../cache:/root/.cache`。
- `start.sh` 每次 boot 逐条 `--apply` 各补丁（幂等）；改源码/配置后**清 `torch_compile_cache`** 再 `docker restart`。

### 2.2 PGO 镜像（可选但推荐）
把 CPython 3.12.13 以 `--enable-shared --enable-optimizations --with-lto`（GCC 11.4）编译出的
`libpython3.12.so.1.0` 覆盖进基础镜像：
```bash
docker run -d --name pgo-build --network none <stock-image> sleep 600
docker cp libpython3.12.so.1.0 pgo-build:/usr/local/python3.12.13/lib/libpython3.12.so.1.0
docker exec pgo-build python3 -VV        # 应显示 Oct 31 2026 / GCC 11.4.0
docker commit pgo-build <your-registry>/vllm-ascend:v0.34.0rc1-openeuler-pgo
docker rm -f pgo-build
```
（ABI 需 Python 3.12.13、glibc ≤2.38；`IMAGE=...-pgo bash run_container.sh` 切换。）

### 2.3 补丁（`patches/`；`start.sh` 每次 boot 幂等重放，全部可 `--revert`/`--status`）
- 补丁为对镜像内 **vLLM 0.34.0 + vllm-ascend 0.34.0rc1** 源文件的幂等改写（`/vllm-workspace/vllm`、`/vllm-workspace/vllm-ascend`）。
  升级版本后 `--status` 会报不匹配，请勿强行套用。
- 首轮 12 项（下表）与后续各轮 KEEP 全部在 `patches/`（§4 总表）；`configs/capacity/start.sh` 按序 `--apply` 其中一部分。
- **Round-13 八项 KEEP** 的 apply 脚本亦在 `patches/`（§4.1），部署后各执行一次 `--apply`（幂等；带 env 的需在 start.sh 导出；
  rope fuse/full 会自装 boot hook，hook 序 fuse < full < exec）。
- `qsa.py` / `qsa_indexer.py` 在每次 boot 被 P1b 复位 → **不要在这两个文件上做普通过补丁**，QSA 侧改动走 `apply_q4_qsa_*`（boot hook）方式。
- 首轮 12 项（全部在 start.sh）：

| 编号 | 脚本 | 作用 |
|---|---|---|
| 前置 | `apply_p1b_v034.py` | QSA 元数据补丁（每次 boot 先还原 `qsa.py`/`qsa_indexer.py` 再打） |
| C3 | `apply_c3_mtp_hidden_copy.py` | MTP hidden prefix copy → custom op（消除 2×256MiB TensorMove） |
| C4 | `apply_c4_routing_cumsum.py` | MoE routing cumsum 融合（type 0） |
| C5 | `apply_fast_expert_mask.py` | expert mask 快路（`Q4_FAST_EXPERT_MASK=2`） |
| C5b | `apply_c5b_mask_triton.py` | mask 比较链 → 单 Triton kernel |
| C6 | `apply_hc_no_textgr.py` | HC 回 Triton 链（绕过慢 CANN TextGatedResidual；`Q4_HC_TEXTGR=0`） |
| C7 | `apply_prep_lazy.py` | `prepare_attn` 懒构建 |
| C7b | `apply_prep_quickcache.py` | `_prepare_gbsa/_prepare_lightning` 签名快缓存 |
| C9 | `apply_ngram_fast.py` | ngram context 融合 Triton（`Q4_FAST_NGRAM=1`） |
| C10 | `apply_gdn_meta_cache.py` | GDN builder identity cache（`Q4_GDN_META_CACHE=1`） |
| C15 | `apply_gbsa_count_fast.py` | GBSA miss 链 → 单 Triton + cu_q 缓存（`Q4_FAST_GBSA_CNT=1`） |
| C17 | `apply_gdn_merged_proj.py` | GDN `in_proj_qkvz`+`in_proj_ba` 合并单 GEMV（bit-exact；`Q4_GDN_MERGED_PROJ=1`） |
| C20 | `apply_npug_capture_limit.py` | npugraph_ex capture_limit 64→512（防达限后永久 fallback eager） |

### 2.4 关键启动参数（`configs/capacity/start.sh`）
```bash
vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 --port 8088 --served-model-name qwen4-35b-a3b-w8a8 \
  --trust-remote-code --quantization ascend \
  --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
  --max-model-len 1048576 --max-num-seqs 32 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.88 --block-size 768 \
  --mamba-ssm-cache-dtype bfloat16 \
  --kv-offloading-size 384 \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_prefill_cudagraph_capture_tokens":4096}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_super_kernel":false,"enable_static_kernel":false}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false,"draft_sample_method":"greedy"}'
```
要点：
- `FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`（C19）：prefill 捕获网格 39 sizes ≤4096；
  `C20`（capture_limit 512）避免捕获数达默认 64 后永久 fallback。
- `--mamba-ssm-cache-dtype bfloat16`：GDN SSM 状态 bf16（实测 +2.6~2.9% code / +5.6% chat；AL/GSM8K 无退化）。
- `enable_npugraph_ex=true`、`enable_super_kernel=false`、`enable_static_kernel=false`（static/super 均已实测否证）。
- 改源码/配置后清 cache 再 restart，否则 `ValueError: too many values to unpack` 等缓存错配。

### 2.5 启动验证
```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8088/health      # 200（首次启动 ~7–10 分钟）
curl -s http://127.0.0.1:8088/metrics | grep -E 'kv_cache_size_tokens|kv_cache_max_concurrency|num_gpu_blocks'
# 期望：kv_cache_size_tokens=5639008、kv_cache_max_concurrency≈5.378、num_gpu_blocks=7502
python3 smoke_test.py http://127.0.0.1:8088      # 1+1=2 / 红图→red
python3 gsm8k_smoke.py --n 50                    # 期望 ≥48/50
python3 bench.py http://127.0.0.1:8088           # essay / code / chat 单流
python3 bench_conc.py http://127.0.0.1:8088      # c1/c8/c16/c32
```

---

## 3. 容量态：DVA 分层 KV + vLLM 原生 KV offload

> **外部来源与引用**：容量态依赖 [**ShabbyWhineYear/qwen4-ascend-dva-kv**](https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv)
> （Apache-2.0，pin commit `1df3094b6993`）的 **DVA 分层 KV** 实现（`qsa_dva_plugin.py`、AscendC kernels、15 个源补丁、shim、hooks）。
> 本项目**不修改、不重新分发**其源码，只按上游方式安装并按 §3.2/§3.3 配置（env / hugepages）。详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

DVA = **Device Virtual Address**：把 host hugepage 以 2MB 页映射到 NPU 可直接访问的 DVA；QSA_MAIN KV 按 block 分为
**L1 HBM 热层**（BF16 零拷贝）与 **L2 Host DRAM**（WHT-4bit 压缩 3.20×）；indexer raw/compressed、GDN、PLE 仍在 HBM 独立池。
只替换 QSA 的 dispatch 路径（`kv_gather_decode`/`kv_gather_flat` → HBM scratch → GBSA），绕开「GBSA 要求 KV dtype == query bf16」对压缩 KV 的阻塞。

### 3.1 前置与安装（在基础栈上）
1. 先按 §2 把**基础栈**完整拉起并验证（同镜像/PGO、同 C19/C20/ssm-bf16、首轮 12 补丁已 applied）。
2. 从上游（pin commit）安装 DVA：`git clone … && git checkout 1df3094b6993`，拷进容器 `/opt/qsa_dva`：
```bash
docker exec qwen4-35b-a3b-w8a8 bash -lc 'rm -rf /opt/qsa_dva && mkdir -p /opt/qsa_dva'
docker cp /tmp/qwen4-ascend-dva-kv/. qwen4-35b-a3b-w8a8:/opt/qsa_dva

# 编译内核（ascend910b4）+ 生成 shim（约 1m20s；upstream prebuilt/ 也有预编译）
docker exec qwen4-35b-a3b-w8a8 bash -lc 'cd /opt/qsa_dva && bash scripts/build_kernels.sh ascend910b4'

# 15 个源补丁（C3 -> DVA -> C3 顺序；wrapper：scripts/apply_dflash2_phase1.py）
docker exec \
  -e Q4_WS=/vllm-workspace \
  -e Q4_C3_SCRIPT=/workspace/deploy/apply_c3_mtp_hidden_copy.py \
  -e DVA_PATCH_SCRIPT=/opt/qsa_dva/scripts/apply_qwen4_opt_patches.py \
  qwen4-35b-a3b-w8a8 \
  python3 /workspace/deploy/apply_dflash2_phase1.py --ops all \
    --patch-script /opt/qsa_dva/scripts/apply_qwen4_opt_patches.py --apply

# hooks + memfabric shim（跳过框架补丁：上面已打）
docker exec -e QWEN4_QSA_SKIP_FRAMEWORK_PATCHES=1 qwen4-35b-a3b-w8a8 \
  python3 /opt/qsa_dva/scripts/install_hooks.py

# 清 cache + restart（不要重建容器）
docker exec qwen4-35b-a3b-w8a8 rm -rf /root/.cache/vllm/torch_compile_cache
docker restart qwen4-35b-a3b-w8a8
```
   校验：`apply_dflash2_phase1.py --status`；hook 文件 `patch/{platform,worker}/__init__.py` 各含 2 处 `qsa_dva_plugin.*`；
   `libmf_hybm_accoffload.so` 由 0B → ~69,960B；manifest 在 `/vllm-workspace/…`。
3. **宿主 hugepages**（DVA_GB=17/卡 → 8 rank × 17GiB = 136GiB + 2GiB 余量 = 138GiB = **70,656 个 2MB 页**）：
```bash
sysctl -w vm.nr_hugepages=70656
echo 'vm.nr_hugepages = 70656' > /etc/sysctl.d/99-qsa-dva-hugepages.conf   # 重启后自动恢复
grep -E 'HugePages_Total|HugePages_Free' /proc/meminfo                    # Total 70656 / Free ~1024
```
   （低占用档：DVA_GB=8 → `vm.nr_hugepages=33792` = 66GiB。）

### 3.2 关键 env（终态 v7；见 `configs/capacity/start.sh`）
```bash
export QWEN4_QSA_DVA_OFFLOAD=1
export QWEN4_QSA_DVA_GB=17            # 每卡 L2 Host DRAM 上限（GiB）；8 = 低占用备选
export QWEN4_QSA_DVA_HBM_BLOCKS=800   # L1 HBM 热层块数（≈614K tokens BF16 零拷贝）
export QWEN4_QSA_KV_MODE=6            # 6 = HYB_K4V4（L1 BF16 + L2 WHT-4bit 3.20×）
export QWEN4_QSA_DVA_SCRATCH_ROWS=192
export QWEN4_QSA_DVA_SCRATCH_MB=448
export QWEN4_QSA_DVA_GDN_BLOCKS=768
export QWEN4_QSA_DVA_PLE_BLOCKS=288
export QWEN4_QSA_DVA_DRAFT_BLOCKS=1536
export QWEN4_QSA_DVA_SOC=ascend910b4
```
> **HBM_BLOCKS 必须按实际可用 KV 显存精确复算**（`Available KV cache memory` / `KV cache size` 日志），不要填 99999：
> plugin 的 `fixed_hbm` 会按 `req_l1_blocks × l1_per_block` 计算并把可用空间压成 1 block。
> 本机 `GPU_MEM_UTIL=0.88`、`MAX_MODEL_LEN=1M`、`BLOCK_SIZE=768`、`MAX_NUM_SEQS=32` → 可用 17.30GiB，
> 对应 `HBM_BLOCKS=800` + `DVA_GB=17` → 7502 blocks。
> 其它保持：C19 + C20、`ssm-bf16`、MTP5、1M、seqs32、block768、prefix caching、engram cpu_offload、`--kv-offloading-size 384`。

### 3.3 启动与验证
```bash
# 清 torch_compile_cache 后 restart（DVA 首次启动 ~10 分钟）
docker restart qwen4-35b-a3b-w8a8
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8088/health     # 200
curl -s http://127.0.0.1:8088/metrics | grep -E 'kv_cache_size_tokens|kv_cache_max_concurrency|num_gpu_blocks'
# 期望：kv_cache_size_tokens=5639008、kv_cache_max_concurrency≈5.378、num_gpu_blocks=7502、mamba_ssm_cache_dtype=bfloat16
docker logs qwen4-35b-a3b-w8a8 2>&1 | grep -E 'Tiered v2|offload_init|NPU KV cache size' | tail
# Qwen4 QSA Tiered v2 [HYB_K4V4 L2=3.20x]: 7502 blocks (~5.76M tokens, blk=768) = L1 HBM[800] … + L2 Host DVA[6702] …
# NPU KV cache size: 5,639,008 tokens, Maximum concurrency for 1,048,576 tokens per request: 5.38x
python3 smoke_test.py http://127.0.0.1:8088 ; python3 gsm8k_smoke.py --n 50 ; python3 bench.py http://127.0.0.1:8088
```
（DVA 8GiB 档：`QWEN4_QSA_DVA_GB=8`、`vm.nr_hugepages=33792` → 3,927 blocks / 2,951,797 tokens / 2.815×；其余 env 同。）

### 3.4 关闭 / 回滚
- **DVA off（同安装、不重装）**：`QWEN4_QSA_DVA_OFFLOAD=0` → 插件 strict no-op → KV 回 1,475,523/1.41×（仅基础栈；源补丁保留）。
- **完全回基础栈（字节级）**：上游 `apply_qwen4_opt_patches.py --ops all --revert`（16 文件）+ 还原 hooks
  `patch/{platform,worker}/__init__.py`、0 字节 `libmf_hybm_accoffload.so`；还原 `start.sh` 的 DVA env 与 hugepages（`sysctl -w vm.nr_hugepages=0` 并删 sysctl 配置，释放 138GiB）。
- 档位切换 helper：`scripts/dva_switch.sh`（参考实现，按实际路径调整）。

### 3.5 容量态代价与注意事项（实测）
- **≤4K 短 prompt prefill 慢 4–6×**（容量换取的主要代价）；920K prompt 约 33% KV 在 L2，prefill 吞吐 ~4.3k tok/s（全 L1 524K ~10.5k tok/s）。
- **DVA plugin 运行期会覆盖** QSA 的 `_dispatch_qsa` / `prepare_positions` / `_persistent_metadata` 等，并绕过 C7/C15 在
  `_prepare_gbsa` / positions 内的部分优化（实测影响噪声级；DVA 收益远大于此）。
- **宿主资源**：hugepages 138 GiB（DVA17）/ 66 GiB（DVA8）；8 rank × 17 GiB `memfabric offload` reserve。
- **不要**把外部 KV 池（AscendStoreConnector + memcache_hybrid）叠加到 DVA 容量态：两者在 KV dtype / block 尺寸上硬冲突
  （DVA `num_blocks=7502` vs QSA L1 4800 / GDN 864 / PLE 512；L2 在 MemFabric host slab，非 device KV tensor），
  共存需定制 DVA-aware connector（未做）。
- **HBM 高水位**：C19 >4096 token fallback 处理长 prompt 后 allocator 高水位可达 32.2/32.8 GB（余 ~0.5 GB）→ 避免长 prompt 并发冲击。

---

## 4. 终态 v7：优化栈与补丁

### 4.1 Round-13 八项 KEEP（三机同栈；终态 v7）

| # | 项 | 补丁（`patches/`） | 关键 env / 机制 | 实测效果 |
|---|---|---|---|---|
| ① | **A1-graph v3**：`lm_head.compute_logits` 入 ACLGraph（仅 rows=6 单桶图，启动期预捕 ×8；运行期不 capture） | `apply_q4_lmhead_graph_v3.py` | `Q4_LMHEAD_GRAPH=1` | c1 −0.77~−0.80 ms；code-only +3–4%；c4/c8 中性 |
| ② | **R13-E v3**：short-fold 双桶图 D1（FULL、num_tokens∈{6,24,48} 且 max(seq)≤2051 → bucket=1） | `apply_q4_qsa_r13_short_bucket_v3.py` | custom-op 动态 bucket | c1 −0.11~−0.15 ms；code-only +1.2% |
| ③ | **M4' v2b**：MoE unperm+gate_add 融合 gather（`_q4_m4_unperm_gate_kernel`） | `apply_q4_moe_m4_gather_v2b.py` | `Q4_M4_FUSED_GATHER=1` | c4 −0.59 / c8 −0.26 / c1 −0.12 ms |
| ④ | **G-A**：GDN leader/follower metadata reuse（`_partition_gdn_groups` guard） | `apply_q4_gdn_meta_reuse_guard.py` | — | GDN 0.47–0.54 ms（−0.65–0.70）；TTFT44 −15 ms |
| ⑤ | **PLE v3**：PLE fast build ①+②+share-align | `apply_q4_ple_fast_build.py` | `Q4_PLE_FAST_BUILD=1`、`Q4_PLE_SHARE_ALIGN=1` | c1 −0.2–0.35 / c8 −0.3–0.8 ms |
| ⑥ | **GDN B**：GDN recurrent 重写 proto1k + launch auto（SO `379b888c`） | `apply_q4_gdn_recurr_protoB.py` | — | C16 agg +2.3%；c4 −3.9% |
| ⑦ | **rope fuse v4.1**：QSA rope 簇融合（1 Triton kernel，bitwise） | `apply_q4_qsa_rope_fuse.py` | boot hook | c1 −0.05–0.12 / c8 −0.1 ms |
| ⑧ | **rope-full**：QSA rope cache gather + mrope merge 单 kernel（bitwise） | `apply_q4_qsa_rope_full.py` | boot hook | c8 −0.19–0.21 / c4 −0.04–0.17 ms；c16 +7–9% |
| — | **quiet logs v2**：非 debug 态静默 `[q4-*]` print + logger | `apply_q4_quiet_logs.py` | `Q4_DEBUG_LOG=1` 恢复 | — |

- 终态：三机同栈（qsa.py `78428db8`；rope hook 序 **fuse(123) < full(124) < exec(125)**；`Q4_LMHEAD_GRAPH=1`、`Q4_M4_FUSED_GATHER=1`）；
  c1 **15.0–15.1 ms**、c4 21.0–22.0、c8 25.7–26.3、c16 1407–1623（gate 1478–1519，ok32）。
- `apply_q4_qsa_rope_fuse.py` 的 hook 序做过修正（v5：若已有 rope-full hook 行则插其前），
  否则 boot 时 fuse 会把自己移到 exec 前、翻转 full→fuse 顺序导致 rope-full 失效。**升级这些补丁务必保序**。

### 4.2 各轮 KEEP 一览

| 轮 | 主题 | 主要 KEEP | 效果 |
|---|---|---|---|
| R1 | 首轮：12 补丁 + DVA 分层 KV + PGO | C3/C4/C5/C5b/C6/C7/C7b/C9/C10/C15/C17/C20；DVA17（KV 5.38×@1M） | 容量态立起 |
| R2 | opt2 算子级（host 减负 → device） | 19 项（G1/G2/P1/RG-v2/HC gatemix+catlass/GBSA tpl/LI meta zero/LUT/compress fast/GDN recurr/norm/conv/MC2 mask/GDN pad/fused vocab embed/dense attn/AG layout/PLE wtap） | step 21.2 → 17.5 ms（**−17.5%**） |
| R4 | eager 尾融合 + RG/shared catlass + TTFT T3 | — | TTFT44 −17.5 ms |
| R5 | DVA17 + vLLM 原生 KV offload（L1-only） | C 方案 | reload 一致 / 前缀容量 |
| R6 | 每 rank 32 GiB + connector fastpath | A1/A2/A3 | decode step ~16.9 ms |
| R7 | S9：关 fast compress | — | c8 **+10–11%** |
| R8 | F3-v3：GDN 别名去重 | — | CPU tier 3,153 / 总 8.05M（+42.8%） |
| R9 | K1-384 + S1 池右尺寸 | `--kv-offloading-size 384`；GDN 768 / PLE 288 / scratch 192·448 | CPU tier 4,730 / 3.62M → **总 9.26M（8.83×@1M）** |
| R10 | 行税包 | routeA v3、gather v3、GDN norm tpT2、HC_BS4 | c4 +3.5–4% 等 |
| R11 | 吞吐第二波 | M5（MoE GMM1-TL）、M6（RG gate/proj）、#27093 `qsa_rmsnorm_mrope`（TTFT 8K −15%） | c4/c8 −0.2–0.3 ms |
| R12 | 复审 + 新项 | **TP2**（#25143 gate_add 适配，翻案）、compress MIN_ROWS=24、pair、HC R12 | c1 −0.12 / c4 −0.52 / c8 −0.39 ms（TP2） |
| R13 | 长线攻坚 | **八项 KEEP**（§4.1） | c1 **15.0–15.1 ms**；code **~233–240 tok/s** |

### 4.3 补丁与资产
- `patches/`（60+ 个 `apply_*.py`）：均为幂等 `--apply` / `--status` / `--revert`；按 `start.sh` 顺序 hook。
- `assets/`：AscendC / Triton 源与 `.so`、wrapper —— `a1_lmhead_graph/`、`gdn_conv_custom/`、`gdn_norm_custom/`、
  `gdn_recurr_custom/`、`hc_bs4/`、`hc_catlass/`、`moe_gmm1_tl/`、`qsa_27093_compress/`、`r13e_short_bucket/`、
  `r13_ga/`、`r13_gdnb/`、`r13_m4/`、`r13_ple/`、`r13_rope/`、`r13_rope_full/`、`rg_shared_custom/`、`tp2_gate_add/`、`src/`。
- `configs/capacity/`：`start.sh`（apply hook 顺序 + env）、`model.env.example`、`run_container.sh`。
- `quantization/`：W8A8（ModelSlim）量化配方与 adapter。
- `scripts/`：bench / eval / smoke / longctx / DVA 切换等（§5）。
- **KV offload C 崩溃修复**（`patches/apply_q4_kvoff_c_l1_lookup_cap_fix.py`；`--apply/--status/--revert`）：
  在 `get_num_new_matched_tokens` 调 `_lookup` 之前，用 L1 预算 `max(0, free-1)//blocks_per_chunk × tokens_per_chunk`
  作为 `max_num_new_tokens` 上限传入 lookup。修复两个只在「32K/4K c32 + offload hit」出现的崩溃：
  `KV offload C: QSA offload load dst block_id >= L1 limit 800` 与 `Chunk ... not found in cache`
  （旧逻辑在 lookup 之后才按 free L1 截断 hit；Mamba 组在 `prefix_cache_retention_interval=0` 下只在 prompt 末边界存 state，
  新边界无 state → `_prepare_load` assert；`free-1` 的 1 块来自 QSA_RAW CircularBuffer group0 的 `_claim_ring_block`
  在 QSA-main external-hit 分配前先取 1 个 L1 块）。零额外 sync/copy；L1 不足时 lookup 返回 0 → 走重算 fallback；
  复测 4 轮 restart→c16→c32（32K/4K 同 seed）全过、性能无回归。

### 4.4 关键 env 开关（`start.sh`；全部可 0/1 回退）
`Q4_FAST_EXPERT_MASK=2`、`Q4_HC_TEXTGR=0`、`Q4_FAST_NGRAM=1`、`Q4_GDN_META_CACHE=1`、`Q4_FAST_GBSA_CNT=1`、
`Q4_GDN_MERGED_PROJ=1`、`Q4_QSA_GBSA_META_TPL=1`、`Q4_QSA_LI_META_ZERO=1`、`Q4_QSA_GBSA_META_LUT=1`、
`Q4_QSA_NO_FILL=1`、`Q4_QSA_DVA_DENSE_ATTN=1`、`Q4_DRAFT_LMHEAD_WO8=1`、`Q4_GREEDY_ARGMAX_NPU=1`、
`Q4_PLE_WTAP_CACHE=1`、`Q4_FUSED_VOCAB_EMBED=1`、`Q4_GREEDY_FINALIZE=1`、`Q4_FUSED_AG_LAYOUT=1`、
`Q4_MOE_SHARED_FUSED=1`、`Q4_MOE_ROUTER_GATEUP=1`、`Q4_MOE_GMM1_TENSOR_LIST=1`、`Q4_GDN_RECURR_CUSTOM=1`、
`Q4_GDN_NORM_CUSTOM=1`、`Q4_MC2_MASK_FAST=1`、`Q4_GDN_PAD_FAST=1`、`Q4_GDN_CONV_ASCENDC=1`、
`Q4_RG_SHARED_CATLASS=1`、`Q4_LMHEAD_GRAPH=1`、`Q4_M4_FUSED_GATHER=1`、`Q4_UNION_META_CACHE=1`、
`Q4_UNION_SPARSE_GEN=1`、`Q4_QSA_ROUTE_A_HOST=1`、`Q4_HC_BS4=1`、`Q4_QSA_S1_RIGHTSIZE=1`、`Q4_KV_OFFLOAD_F3V3=1`、
`Q4_PLE_FAST_BUILD=1`、`Q4_PLE_SHARE_ALIGN=1`、`Q4_QSA_COMPRESS_FAST=0/1`（S9 后容量态 = 0）……

---

## 5. 评测脚本（`scripts/`）

| 脚本 | 用途 |
|---|---|
| `bench.py` | 单流 essay/code/chat（512 tok，temp0，thinking off，r1 丢弃、r2–rN 中位） |
| `bench_conc.py` | 并发 aggregate（c1/c8/c16/c32） |
| `eval_bench.py` | GSM8K / GPQA-Diamond（`--suite gpqa --gpqa-limit 198 --concurrency 8 --thinking 1 --max-tokens 0 --tag ...`；`--max-tokens 0` = 不设 token 预算） |
| `gsm8k_smoke.py` | GSM8K 50 题门禁 |
| `smoke_test.py` / `smoke_moe.py` | 1+1 / 红图 / MoE 文本 smoke |
| `longctx_test.py` | 长上下文 needle |
| `dva_switch.sh` | DVA 档位切换/回滚 helper（参考实现） |
| `apply_dflash2_phase1.py` / `calc_dva_tp8.py` | DVA 补丁编排（C3→DVA→C3）/ TP8 DVA 容量复算 |

数据（自行下载）：GSM8K test（openai/gsm8k `gsm8k_test.jsonl`）；GPQA-Diamond（Idavidrein/gpqa `gpqa_diamond.csv`，198 题）。

---

## 6. 已实测否证（不要重复尝试；同机单变量 A/B，差于基线）

- `enable_super_kernel=true` / `enable_static_kernel=true`：CANN TBE E89999 / aicore exception；
  `enable_fused_mc2=2`（MegaMoe）：−8.9%，1M 下 KV OOM；`--renderer-num-workers 8`：prefill 0.86–1.04 s（基线 0.27–0.30）；
  `max_prefill_cudagraph_capture_tokens=8192` 无收益；`weight_nz_mode=2` / `HCCL_ALGO=NHR_V1` / `OMP_PROC_BIND=true` 无效。
- DFlash2 Phase-1：AL 3.98 < 4.0、step 33.3 ms（更慢）；外部 KV 池 + DVA17 启动断言失败；
  HC GEMV int8（v1–v5）、W8A8-GDN overlay（+1.06–1.66 ms）、MegaMoe EP8、CJ-3 / CJ-5、短折叠 device 动态、
  A4-merge / A4、batch-sharded sampling（无 pynccl → HCCL all_to_all 抵消）、pack、AL K4/K6、G-cheap、
  HC R14 int8、AIV cn2、GDN B 之外的 GDN 重写变体、KV fp8（GBSA dtype 阻塞）……
- **TTFT 专项（R15，0 KEEP）**：关 prefill 捕获（C1）、cap1024+MC2 解耦（C1c）、H-prep-item-hoist、
  DVA req-hoist、host-sync 诊断、HC prefill A 包（H3u+H1a+H2a）—— 全部否证 / 归档（§7）。
- 逐条数据与回滚记录见 git 历史（旧版逐轮章节）与各轮台账。

---

## 7. TTFT：测量协议与基线（R15 专项）

### 7.1 协议（重要）
- **每窗**：clean `model.env`（无 profiler-config）+ **清 `torch_compile_cache` 后 restart** + settle ≥30 s + warmup + rounds ≥5
  （min/med/max），全档唯一 salt（`--salt-compensate 11`），`cached_delta=0` 校验，A-B-A 配对（base drift >5% 标 UNSTABLE）。
- **stale compile cache 会显著变慢**：2728 曾从 1.20 s（stale）→ 0.484 s（cleared）；300/512 也曾 0.27/0.56 → 0.15。
- `profiler-config` 会扰动 TTFT（实测 0.87 vs 0.48 级差）；trace 窗独立跑，完事恢复 clean 再 restart。
- 结论：**清 cache 重启后的干净状态**才是本栈的真实 TTFT。

### 7.2 基线（clean + cleared）
| prompt tokens | 44 | 128 | 160 | 192 | 300 | 512 | 900 | 1024 | 1500 | 2728 | 7751 | 11676 | 29961 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TTFT (s) | 0.155 | 0.152 | 0.148 | 0.144 | 0.151 | 0.145 | 0.147 | 0.148 | 0.366 | 0.484 | 0.712 | 0.986 | 2.347 |

### 7.3 候选与结论（0 KEEP）
| 候选 | 结果 |
|---|---|
| C1：关 prefill cudagraph 捕获（cap 4096→0） | **否**：2728 −0.55 s 但小档 +0.17 s / 长档 +0.14–0.19 s / 吞吐 −2~−7%（cap 兼作 max_num_tokens） |
| C1b / C1c：cap 1024 + `Q4_MC2_MAX_TOKENS=4096` 解耦 | **否**：2728 0.677 vs base 0.484（更差）；512/1500/长档亦不稳 |
| H-prep-item-hoist（mamba753 `.item` 改 CPU） | **NULL**：4096 Δ +3.3%（U）；该 `.item` 实为**死分支**（`input_batch.max_query_len` 已由 model_runner 设为 CPU int） |
| DVA req-hoist / host-sync 诊断 | **无收益**：`dva-union-diag` 全部 `all_l1=True`（早退）；mamba753 0 次、`dp_sync` 0、`qsa_prep_out` 0（graph） |
| HC prefill A 包（H3u up `mm(x,W_up^T)`、H1a AIV cn3f、H2a gm rp2/BS2048） | **否**：A-B-A 11676 +0.8% / 29961 +0.8% / 2728 0.0%（micro 预期 −5% / −3.2–3.5% 未现）；**RCA 未决**（patch 生效、条件满足、H2a/H3u 应命中；H1a glue/SO 静默 fallback 无法静态证） |
| D2 / D4 / D9 / GBSA T3·T4 / 其它微项 | 不投 / 降级 |

### 7.4 教训
- **op micro ≠ E2E**：单算子 micro 的 −49% 不能直接折算（服务 trace 份额 17–28%、边界 81/forward、eager vs 流水）；
- verify 只核文件 sha 不够 → 需 arm-trace 或 runtime counter 验路径命中（静默 fallback 会骗过 sha 校验）；
- host-sync `.item` 计数 ≠ 时长；trace 数据必须采于 cleaned 态；
- dead-branch 核查（mamba753）；C16 gate 需 idle+warm（冷启动 gate 会假低）。

---

## 8. 版本指纹

| 项 | 值 |
|---|---|
| 镜像 | `quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler` / `...-pgo`（image id `2ec1f220d55e`） |
| Python | 3.12.13（PGO lib：Oct 31 2026, GCC 11.4.0） |
| torch / torch_npu | 2.10.0 / 2.10.0.post7 |
| vLLM / vllm-ascend | 0.34.0 / 0.34.0rc1 |
| CANN / HDK | 9.3.0.P257 / 26.2.RC1（driver 26.2.rc1 / firmware 9.2.0.2.200） |
| 模型 | Qwen4-35B-A3B W8A8 ModelSlim + MTP head（新头 `f3341239…`）；`MAX_MODEL_LEN=1048576`、`MAX_NUM_SEQS=32`、`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88` |
| 终态栈 | 终态 v7：c1 15.0–15.1 ms；gate 336 行 FAIL 0；仓库 `b348afb` |

独立复现：按本指南在另一台 8×910B4 从零复现容量态已通过（KV 5,639,008 / 5.378× / 7,502 blocks、GSM 50/50、needle 131K、smoke PASS）；
踩坑：旧 MTP 头（AL 2.7）→ 换新头；HDK 升级对 warm bench 无影响。

---

## 9. 引用与许可 / 致谢

详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

- [ShabbyWhineYear/qwen4-ascend-dva-kv](https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv)（Apache-2.0）—— DVA 分层 KV（plugin / AscendC kernels / 源补丁）；
- [CJYLZS/vllm-ascend-deepseek-v41-a2](https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2) —— 外部 DRAM KV 池、环境调优等（与 DVA 实测不兼容，未启用）；
- [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) —— DVA 分层 KV 思路来源；
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) —— DFlash2 草稿模型（实测否证，未启用）；
- [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)、vLLM、vLLM-Ascend、MemFabric、ModelSlim 社区。

> 本文档为社区复现指南，不含任何真实环境的 IP、口令或凭证（均为示例占位符，见文首「脱敏」）。
