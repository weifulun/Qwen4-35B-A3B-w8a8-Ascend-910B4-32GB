# Qwen4-35B-A3B（W8A8）· 单机 8×Ascend 910B4 32GB · vllm-ascend v0.34.0rc1

在**单机 8× Ascend 910B4 32GB** 上以 vLLM（vllm-ascend v0.34.0rc1 / vLLM 0.34.0）部署
`Qwen4-35B-A3B` W8A8（ModelSlim 量化 + MTP 投机解码，1M 上下文）的一套**容量态**推理方案与源码级性能补丁集。

项目包含两部分：

- **容量态 KV 体系**：QSA DVA 分层 KV（L1 HBM BF16 热层 + L2 Host DRAM WHT-4bit 压缩层）
  + vLLM 原生 KV offload（L1-only，CPU tier），支撑 131K–920K 长上下文与高并发；
- **源码级优化补丁集**（终态 v7，八项 KEEP）：面向 vllm-ascend v0.34.0rc1 的 60+ 补丁与算子资产
  —— 图/调度与采样（A1-graph v3、short-fold 双桶图）、QSA（rope fuse v4.1、rope-full）、GDN（G-A、GDN B）、
  MoE（M4' v2b、M5）、HC / 小 GEMM、DVA、启动与 PGO。

> 复现步骤、逐项补丁与实测记录见 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**；
> 配置 / 补丁 / 脚本在 [`v0.34.0rc/`](v0.34.0rc/)；外部引用与许可声明见
> [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)；后续机会点见
> [`v0.34.0rc/NEXT-OPPORTUNITIES.md`](v0.34.0rc/NEXT-OPPORTUNITIES.md)。

---

## 亮点

| 项 | 实测（单机 8×910B4 32GB，终态 v7） |
|---|---|
| **KV tokens（DVA 池）** | **5,639,008**（5.38×@1M），7,502 blocks（L1 HBM 800 + L2 Host DRAM 6,702） |
| **前缀内容容量合计** | **9,259,274 tokens**（≈8.83×@1M；CPU offload tier 4,730 chunks / 3,620,266 tokens） |
| **单流解码** | **code-only×8 ≈ 233–240 tok/s**（decode step 15.0–15.1 ms，AL 3.85–3.95） |
| **并发聚合吞吐**（512 tok 输出） | c4 **≈ 589–645** / c8 **≈ 946–969** / c16 **≈ 1452–1520** tok/s（C16 gate 1478–1519，ok32） |
| **长上下文** | needle 131K / 262K / 920K PASS；2×920K 并发 PASS；32×131K 并发 PASS |
| **精度** | GSM8K 50/50（100 题 96–100/100）；**GPQA-Diamond 88.55%**（thinking xhigh、无 token 预算、temp=1 / top_p=0.95；官方 ≈86.9%） |
| **TTFT（clean cache 态）** | 44 **0.155 s** / 512 0.145 / 1500 0.366 / 2728 0.484 / 7751 0.712 / 11676 0.986 / 29961 2.347 s |

---

## 性能数据

**硬件 / 配置**：单机 8× Ascend 910B4 32GB（A2），TP8 + EP8，W8A8 + **MTP spec5**；
`MAX_MODEL_LEN=1048576`、`MAX_NUM_SEQS=32`、`MAX_NUM_BATCHED_TOKENS=16384`、`BLOCK_SIZE=768`、
`GPU_MEM_UTIL=0.88`、`--mamba-ssm-cache-dtype bfloat16`、`--kv-offloading-size 384`、
`FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`。
口径：`temperature=0`、thinking 关闭、512 token 输出；真机实测。

### 解码吞吐（终态 v7）

| 项 | 值 |
|---|---:|
| decode step（ms） | c1 **15.0–15.1**；c4 21.0–22.0；c8 25.7–26.3；c16 33.9–34.8 |
| 投机接受长度 AL | 3.85–3.95（c1 / c8 / c16）；c4 3.80–3.85 |
| 单流：code-only×8 中位（warm） | **≈ 233–240 tok/s** |
| 并发聚合（c1 / c4 / c8 / c16） | ≈ 236–244 / 589–645 / 946–969 / 1452–1520 tok/s |
| C16 gate（16 并发 × 512 tok，ok32） | aggregate **1478–1519 tok/s**（floor 1400） |

- C1 250 tok/s 目标**未达**（需 decode ≤ 14.5 ms，当前 15.0–15.1）；c4 / c8 也略有差距（见 `NEXT-OPPORTUNITIES.md`）。
- 容量态下 DVA 走 union gather→scratch，≤4K 短 prompt prefill 较纯 HBM 方案慢（容量换取的主要代价，
  详见 `v0.34.0rc/README.md §3.5`）。

### TTFT（clean cache 态）

> 口径：clean `model.env` + **清 `torch_compile_cache` 后重启** + settle / warmup + 多轮中位；
> prompt 为唯一 salt（prompt tokens 略有 +10 偏移）。stale compile cache 会显著变慢（2728 可到 1.2 s），
> 复现 TTFT 时务必清 cache 再测（协议见 `v0.34.0rc/README.md §7`）。

| prompt tokens | 44 | 128 | 160 | 192 | 300 | 512 | 900 | 1024 | 1500 | 2728 | 7751 | 11676 | 29961 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TTFT (s) | 0.155 | 0.152 | 0.148 | 0.144 | 0.151 | 0.145 | 0.147 | 0.148 | 0.366 | 0.484 | 0.712 | 0.986 | 2.347 |

- 44–1024 tokens 为 ~0.145–0.155 s 平台；1500 起随 chunked prefill 阶梯上升；长 prompt 近似线性（≈0.092 s / 1k tokens at 2728–7751）。
- R15 对 TTFT 做了专项优化（cap/图、host-sync、HC prefill A 包等）——**全部否证、0 KEEP**，详见 `v0.34.0rc/README.md §7`。

### KV 容量 / 显存

| 项 | 容量态 |
|---|---:|
| **KV tokens（DVA 池）** | **5,639,008** |
| **@1M 并发** | **5.378×** |
| KV blocks | 7,502（L1 HBM 800 + L2 Host DRAM 6,702） |
| L1 / L2 | L1 6.45 GiB（614K tok BF16 零拷贝）+ L2 16.87 GiB/卡（WHT-4bit 3.20×） |
| HBM KV 占用/卡 | 11.67 GiB（npu-smi 余量 ~5.6 GB） |
| 宿主 hugepages | 138 GiB（70,656×2MB，`DVA_GB=17`/卡；固定池 GDN 768 / PLE 288 / scratch 192·448） |
| **+ CPU offload tier**（`--kv-offloading-size 384`，L1-only） | **4,730 chunks / 3,620,266 tokens**（pinned 48 GiB/rank） |
| **前缀内容容量合计** | **9,259,274 tokens（≈8.83×@1M）**；KV 5,639,008 / 7,502 不变 |

### 长上下文 / 极限压测

| 测试 | 结果 |
|---|---|
| needle 131K | PASS |
| needle 262K | PASS |
| needle 920K（命中 L2 层） | PASS |
| **2×920K 并发**（1.84M active tokens） | **2/2 PASS** |
| **32×131K 并发**（3.93M active tokens ≈3.75×1M） | **32/32 PASS** |

### 精度（W8A8）

| 数据集 | 结果 | 官方 baseline |
|---|---:|---:|
| GSM8K（50 题 / 100 题） | **50/50**；100 题 96–100/100 | — |
| **GPQA-Diamond**（198 题；thinking xhigh；无 token 预算；temp=1 / top_p=0.95） | **88.55%** | ≈ **86.9%** |

→ GPQA-Diamond 88.55% 不低于官方 ≈86.9%：**无精度损失**（含 `ssm-bf16` 与 DVA 压缩 KV）。

### 稳定性

- c8 soak 30 min **768/768 ok**（432.8 tok/s）；host hugepages 70,656 / Free 1,024 稳定；ERROR/Traceback 0；
- 256 GiB pinned 场景：MemTotal 2010 GiB、MemAvailable 1435 GiB，138 GiB hugepages + pinned，无 OOM/swap/ERROR。

---

## 部署栈

- **基础**：PGO 镜像（CPython 3.12.13 PGO+LTO 定制）+ vllm-ascend v0.34.0rc1 + 60+ 源补丁
  + `FULL_AND_PIECEWISE`（`max_prefill_cudagraph_capture_tokens=4096`）
  + `--kv-offloading-size 384` + DVA17（`QWEN4_QSA_KV_MODE=6`，L1 800 HBM blocks / L2 host WHT-4bit）
  + MTP spec5 + `ssm-bf16`。
- **补丁 / 资产**：`v0.34.0rc/patches/`（`apply_*.py`，`--apply/--status/--revert` 幂等）与
  `v0.34.0rc/assets/`（AscendC / Triton 内核、wrapper、`.so`）。
- **一键部署**：`v0.34.0rc/deploy.sh`（容量态）。
- **配置**：`v0.34.0rc/configs/capacity/{start.sh, model.env.example, run_container.sh}`。

**快速开始**（详见 [`v0.34.0rc/README.md`](v0.34.0rc/README.md)）：

```bash
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git
git -C qwen4-ascend-dva-kv checkout 1df3094b6993
bash v0.34.0rc/deploy.sh --mode capacity --qsa-src ./qwen4-ascend-dva-kv --ip <HOST_IP> --nic <NIC>
```

> 需要 `quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler-pgo` 镜像（或按指南 §2.2 自行构建）、
> Qwen4-35B-A3B W8A8（ModelSlim）权重（含 **新 MTP 头**，见指南 §1.3）与 8×910B4 32GB 机器。

---

## 已实测否证（摘要，勿重复）
- `enable_super_kernel` / `enable_static_kernel`：CANN TBE 报错；`enable_fused_mc2=2`（MegaMoe）−8.9% + 1M OOM；
  `max_prefill_cudagraph_capture_tokens=8192` 无收益；DFlash2 草稿（AL 3.98、step 33.3 ms）更慢；
  HC GEMV int8（v1–v5）、W8A8-GDN overlay、MegaMoe EP8、CJ-3/CJ-5、短折叠 device 动态、A4-merge 等。
- **TTFT 专项（R15）**：关 prefill 捕获（C1）、cap1024+MC2 解耦（C1c）、H-prep-item-hoist、
  DVA req-hoist、host-sync 诊断、**HC prefill A 包（H3u+H1a+H2a）** 等 —— 全部否证 / 归档。
- 完整清单见 `v0.34.0rc/README.md §6` 与 `§7`。

## 后续机会点

见 [`v0.34.0rc/NEXT-OPPORTUNITIES.md`](v0.34.0rc/NEXT-OPPORTUNITIES.md)（C1 250 / c4·c8 的剩余 gap、
host 采样路径、GDN/MoE 深水、TTFT 大项等）。

## 引用与声明（摘要）

- **ShabbyWhineYear/qwen4-ascend-dva-kv**（Apache-2.0，pin `1df3094b6993`）—— 容量态 DVA 分层 KV
  （plugin / AscendC kernels / 源补丁 / shim）；**本仓库只引用并给出安装配置，不重分发其源码**。
- **CJYLZS/vllm-ascend-deepseek-v41-a2**（pin `6472993`）—— 外部 DRAM 前缀池调研参考（与 DVA 不兼容，不启用）。
- **MiniMax-AI/MFlashKV**（DVA 思路来源）、**RadixArk/Qwen4-35B-A3B-Dflash2**（草稿模型，未启用）、
  **Qwen/Qwen4-35B-A3B**、**vLLM / vLLM-Ascend**、**GSM8K / GPQA** 数据集。
- 完整声明、许可证与脱敏说明见 [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)。

> **脱敏**：本仓库所有 IP（`192.0.2.x`）、网卡名（`eth0`）、主机名、路径均为示例占位符，不含任何真实环境地址或凭证。
