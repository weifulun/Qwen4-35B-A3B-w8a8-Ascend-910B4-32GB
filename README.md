# Qwen4-35B-A3B（W8A8）· 8×Ascend 910B4 32GB · vllm-ascend v0.34.0rc1

在**单机 8×Ascend 910B4 32GB** 上以 vLLM（vllm-ascend v0.34.0rc1）部署 `Qwen4-35B-A3B` W8A8
（ModelSlim 量化 + MTP 投机解码，1M 上下文）的一套**容量态**推理方案与源码级性能补丁。

项目包含两部分：

- **容量态 KV 体系**：QSA DVA 分层 KV（L1 HBM BF16 热层 + L2 Host DRAM WHT-4bit 压缩层）
  + vLLM 原生 KV offload（L1-only，CPU tier），支撑 131K–920K 长上下文与高并发；
- **吞吐优化补丁集**：面向 vllm-ascend v0.34.0rc1 的源码补丁与算子资产
  （QSA/LIv2、MoE gate+路由、HC/小 GEMM、DVA gather、图/启动配置等）。

> 完整复现步骤、逐项补丁与实验记录见 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**；
> 配置/补丁/脚本在 [`v0.34.0rc/`](v0.34.0rc/)；外部仓库引用与许可声明见
> [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)。

---

## 亮点

| 项 | 实测（单机 8×910B4 32GB） |
|---|---|
| **KV tokens（DVA 池）** | **5,639,008**（5.38×@1M），7,502 blocks（L1 HBM 800 + L2 Host DRAM 6,702） |
| **前缀内容容量总令牌数** | **9,259,274**（≈8.83×@1M；CPU offload tier 4,730 chunks / 3,620,266 tokens） |
| **单流吞吐（tok/s）** | essay 107–126 / **code 221–230** / chat 163–176 |
| **并发聚合吞吐（tok/s，512 token 输出）** | c1 171 / c8 743 / c16 1,169 / c32 1,830 |
| **长上下文** | needle 131K / 262K / 920K PASS；2×920K 并发 PASS；32×131K 并发 PASS |
| **精度** | GSM8K 50/50（100 题 97–100/100）；**GPQA-Diamond 88.55%**（thinking xhigh、无 token 预算、temp=1/top_p=0.95；官方 ≈86.9%） |

---

## 性能数据

**硬件/配置**：单机 8× Ascend 910B4 32GB（A2），TP8 + EP8，W8A8 + **MTP spec5**，`MAX_MODEL_LEN=1048576`、
`MAX_NUM_SEQS=32`、`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88`、`--mamba-ssm-cache-dtype bfloat16`、
C19 `FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`。
口径：`temperature=0`、thinking 关闭、512 token 输出；真机实测。

### 单流吞吐（tok/s）

| 负载 | 容量态 |
|---|---:|
| essay（散文） | 107–126 |
| code（代码） | 221–230 |
| chat（对话） | 163–176 |

- 投机接受长度 AL **3.86–3.90**，decode step **16.78–17.16 ms**（MTP5）；TTFT44 warm **132–142 ms**。
- TTFT（warm，prompt tokens）：2K **0.40–0.46 s**；8K **0.65–0.86 s**；131K **≈10.3–10.6 s**。
- 容量态下 DVA 走 union gather→scratch，≤4K 短 prompt prefill 较纯 HBM 方案慢 4–6×（容量换取的主要代价）。

### 并发聚合吞吐（tok/s，512 token 输出）

| 并发 | 容量态 |
|---|---:|
| c1 | 171 |
| c8 | 743 |
| c16 | 1,169 |
| c32 | 1,830 |

### KV 容量 / 显存

| 项 | 容量态 |
|---|---:|
| **KV tokens（DVA 池）** | **5,639,008** |
| **@1M 并发** | **5.378×** |
| KV blocks | 7,502（L1 HBM 800 + L2 Host DRAM 6,702） |
| L1 / L2 | L1 6.45 GiB（614K tok BF16 零拷贝）+ L2 16.87 GiB/卡（WHT-4bit 3.20×） |
| HBM KV 占用/卡 | 11.67 GiB（npu-smi 余量 ~5.6 GB） |
| 宿主 hugepages | 138 GiB（70,656×2MB，`DVA_GB=17`/卡） |
| **+ CPU offload tier**（`--kv-offloading-size 384`，L1-only） | **4,730 chunks / 3,620,266 tokens**（pinned 48 GiB/rank；S1 池右尺寸 GDN768/PLE288/scratch 192·448） |
| **前缀内容容量合计** | **9,259,274 tokens（≈8.83×@1M）**；KV 5,639,008 / 7,502 不变 |

### 长上下文 / 极限压测

| 测试 | 结果 |
|---|---|
| needle 131K | PASS，TTFT 10.4 s |
| needle 262K | PASS，TTFT 18.2–22.7 s |
| needle 920K（命中 L2 层） | **PASS**，TTFT 220 s |
| **2×920K 并发**（1.84M active tokens） | **2/2 PASS**，wall 553 s，HBM 余 ~5.5 GB |
| **32×131K 并发**（3.93M active tokens ≈3.75×1M） | **32/32 PASS**，wall 314 s |

### 精度（W8A8）

| 数据集 | 结果 | 官方 baseline |
|---|---:|---:|
| GSM8K（50 题 / 100 题） | **50/50**；100 题 97–100/100 | — |
| **GPQA-Diamond**（198 题；thinking xhigh；无 token 预算；temp=1 / top_p=0.95） | **88.55%** | ≈ **86.9%** |

→ GPQA-Diamond 88.55% 不低于官方 ≈86.9%：**无精度损失**（含 `ssm-bf16` 与 DVA 压缩 KV）。

### 稳定性

- c8 soak 30 min **768/768 ok**（432.8 tok/s）；host hugepages 70,656 / Free 1,024 稳定；ERROR/Traceback 0；
- 256 GiB pinned 场景：MemTotal 2010 GiB、MemAvailable 1435 GiB，138 GiB hugepages + pinned，无 OOM/swap/ERROR。

---

## 部署栈

- **基础**：PGO 镜像（CPython 3.12.13 PGO+LTO）+ vllm-ascend v0.34.0rc1 + 12 项源补丁
  + C19 `FULL_AND_PIECEWISE` + `max_prefill=4096` + `--mamba-ssm-cache-dtype bfloat16`
  + MTP5 + 1M / seqs32 / block768 / util0.88；
- **DVA Phase-2b**：`QWEN4_QSA_DVA_OFFLOAD=1`、`DVA_GB=17`、`HBM_BLOCKS=800`、`KV_MODE=6`（HYB_K4V4）、
  `GDN=864`、`PLE=512`、`SCRATCH_MB=640`；宿主 `vm.nr_hugepages=70656`；
  上游 `ShabbyWhineYear/qwen4-ascend-dva-kv` 的 15 源补丁 + plugin + AscendC kernels + shim；
- **vLLM 原生 KV offload**（L1-only）：`--kv-offloading-size 384`、`AscendOffloadingConnector`；
  QSA-main L1 800 块（b<800）；补丁：plugin/config/connector/scheduler + fastpath；
- **吞吐补丁集**（源级，可独立开关）：QSA rmsnorm_mrope persistent（#27093）、QSA compress persistent
  （#27093，MIN_ROWS=24）、MoE GMM1 tensor_list（M5）、MoE gate_add 融合（TP2）、RG/shared 小 GEMM catlass（M6）、
  HC glue v3 + hc_bs4、pair union sparse gen（#24626/#26204）、DVA gather v3/dense、GDN norm、routeA v3 等。
  对应补丁脚本与二进制资产见 [`v0.34.0rc/patches/`](v0.34.0rc/patches/) 与
  [`v0.34.0rc/assets/`](v0.34.0rc/assets/)。
- **运行日志**：非 debug 态关闭自定义调试打印/日志、只保留原生 vllm/vllm-ascend 日志
  （`apply_q4_quiet_logs.py` 安装 sitecustomize 过滤 `[q4-*]` 的 print 与 logger 记录；设 `Q4_DEBUG_LOG=1` 可临时恢复）。

---

## 版本指纹与硬件

- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`（openEuler 24.03 SP4 / glibc 2.38 /
  Python 3.12.13 / torch 2.10.0 / torch_npu 2.10.0.post7 / vLLM 0.34.0 / vllm-ascend 0.34.0rc1 /
  CANN 9.3.0.P257）；PGO 版 `…-pgo`（libpython md5 `33d883bcc7210ea8ca34329f1c2f70f6`）。
- HDK：26.2.RC1（driver 26.2.rc1 / firmware 9.2.0.2.200）。
- 模型：Qwen4-35B-A3B W8A8 ModelSlim + **12-07 更新版新 MTP 头**
  （`quant_model_weights-00020-of-00020.safetensors` md5 `a58fa4744df41e612701ab38c66a9189`；
  旧头 md5 `5757d6f5…` 会使 AL 2.7、code/chat 慢 ~28%/17%）；1M 上下文。

## 快速开始

1. 读 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**（前置 → 基础栈 → DVA 分层 KV → native KV offload →
   验证 → 回滚 → 否证清单）；
   或直接 **一键部署**：`bash v0.34.0rc/deploy.sh --mode capacity --qsa-src ./qwen4-ascend-dva-kv --ip <HOST_IP> --nic <NIC>`。
2. 用 [`v0.34.0rc/configs/capacity/`](v0.34.0rc/configs/capacity/) 的 `start.sh` / `model.env.example` /
   `run_container.sh`（**IP 已脱敏为示例占位符**）；W8A8 权重的**量化配方**
   （msmodelslim 26.1.0 + adapter：`qwen4_w8a8.yaml` 等）见 [`v0.34.0rc/quantization/`](v0.34.0rc/quantization/)；
   [`v0.34.0rc/patches/`](v0.34.0rc/patches/) 是补丁脚本；[`v0.34.0rc/scripts/`](v0.34.0rc/scripts/)
   是 bench / eval / smoke / 长上下文 / DVA 切换工具。
3. 改任何源码或配置后清 `torch_compile_cache` 再重启（否则编译缓存错配）；
   `available KV` 复算 `HBM_BLOCKS`（禁填 99999）。

---

## 已实测否证（不要重复试）

- 配置/系统类：`enable_super_kernel=true` / `enable_static_kernel=true`（CANN TBE / aicore 异常）、
  `fused_mc2=2`（−8.9% 且 1M OOM）、`--renderer-num-workers 8`（prefill 慢 3×）、`weight_nz_mode=2`、
  `HCCL_ALGO=NHR_V1`、`OMP_PROC_BIND=true`、MTP K7、DFlash2 Phase-1（AL 3.98、step 33.3 ms）、
  外部 DRAM KV 池与 DVA17 不兼容、H3b/H3c 图桶、`batch 32768/65536`、`async off`、`lean v2` 等；
- 容量线：L1↑（1300/1250/auto）、K1-512（C1 −2.5~−4% / bench −7~−8%）、GB34、外部池叠加 DVA17；
- 算子/融合线：QSA fused projection、HC 部分融合 / combine_norm 行复用（#22538）、HC_GEMV int8、
  W8A8-GDN overlay、GMM T1、GMM2 tensor_list、MoE gating/routing/unpermute 改写、C2a、C17 prep fusion、
  多流重叠（CJ-3）、LIv2 短折叠（NPUGraph capture 冻结 host gate → needle 131K FAIL）、
  dense fusion（单 kernel 丢 split-KV，长 vis 反慢）、pack 2D、batch-sharded sampling（HCCL all_to_all 抵消）、
  AL num_spec 4/6 扫描等；
- 方法学：数值门禁需全量 GSM50/100 + needle + safety + verify；性能对照须同窗/交错 A-B-A；
  GEMV 类 tiling 收益要冷权重验证。

更完整的逐项记录（含回滚与数据）见 `v0.34.0rc/README.md`。

## 已知 headroom（下一步方向）

- host 侧采样路径：`sample_tokens` ≈5.5–6.5 ms/step（占 wall 86%，host 接近关键路径）——
  `compute_logits` 0.70–0.98 ms（其中 lm_head vocab TP all-gather 0.39–0.52 ms 最大单项）、
  Rejection verify 1.25–1.50 ms、spec.propose 1.9–2.3 ms（ACL replay host launch 固有）；
- GDN recurrent 重写、lm_head dispatch 融合（w8a8 2 op dispatch）、Rejection verify 减 launch、
  #27093 子项（pack/GBSA prep/HC combine）、短折叠 device 动态重设计、pair multi-req、retention v2b 等。

## 引用与声明（摘要）

- **ShabbyWhineYear/qwen4-ascend-dva-kv**（Apache-2.0，pin `1df3094b6993`）—— 容量态 DVA 分层 KV
  （plugin/AscendC kernels/15 源补丁/shim）；**本仓库只引用并给出安装配置，不重分发其源码**。
- **CJYLZS/vllm-ascend-deepseek-v41-a2**（pin `6472993`）—— 外部 DRAM 前缀池调研参考（与 DVA 不兼容，不启用）。
- **MiniMax-AI/MFlashKV**（DVA 思路来源）、**RadixArk/Qwen4-35B-A3B-Dflash2**（DFlash2 草稿模型，未启用）、
  **Qwen/Qwen4-35B-A3B**、**vLLM / vLLM-Ascend**、**GSM8K / GPQA** 数据集。
- 完整声明、许可证与脱敏说明见 [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)。

> **脱敏**：本仓库所有 IP（`192.0.2.x`）、网卡名（`eth0`）、主机名、路径均为示例占位符，不含任何真实环境地址或凭证。
