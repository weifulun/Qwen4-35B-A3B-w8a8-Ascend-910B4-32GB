# Qwen4-35B-A3B（W8A8）· 8×Ascend 910B4 · vllm-ascend v0.34.0rc1

在**单机 8×Ascend 910B4 32GB**（A2）上拉起 `Qwen4-35B-A3B` W8A8（ModelSlim 量化，含 MTP 头）的 vLLM 服务，
提供**两种形态**（真机实测，2026-12-19）：

- **速度态** —— 单流解码最快；
- **容量态** —— 速度态 + **QSA DVA 分层 KV**（L1 HBM BF16 热层 + L2 Host DRAM WHT-4bit 压缩层），KV 容量 **5.38×1M**、32×131K 并发。

> 完整复现步骤见 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**；配置/补丁/脚本在 [`v0.34.0rc/`](v0.34.0rc/)
> 外部仓库引用与许可声明见 [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)；

---

## 性能数据

**硬件/配置**：单机 8× Ascend 910B4 32GB（A2），TP8 + EP8，W8A8 + **MTP spec5**，`MAX_MODEL_LEN=1048576`、
`MAX_NUM_SEQS=32`、`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88`、`--mamba-ssm-cache-dtype bfloat16`、
C19 `FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`。
口径：`temperature=0`、thinking 关闭、512 token 输出；bench r1 丢弃、r2–r6 取中位。全部为真机实测。

### 单流吞吐（tok/s）

| 负载 | **速度态** | **容量态**（DVA17/mode6） |
|---|---:|---:|
| essay（散文） | **96.3–98.7** | **119–121** |
| code（代码） | **184.5–185.05** | **234.9**（109 错峰）/ **227.9**（110） |
| chat（对话） | **142.3–142.6** | **168–171** |

- 速度态：投机接受长度 AL **3.87**、step **20.95 ms**（PGO 镜像）；容量态（第三轮终态）：AL **3.86–3.90**、step **16.78–17.16 ms**（MTP5），两机 109/110 实测。
- **容量态第二轮（opt2）**：step 21.23/21.07 → 17.51 / 17.73–17.76 ms；**第三轮（2026-12-20）**：eager 尾 3 项（G5b+tpl_fast+no-fill）+ RG/shared catlass 小 GEMM + TTFT T3 → **109 step 16.781/16.787、code 单流 bench 234.9 tok/s**；110 step 17.15/17.16、code 227.9。补丁/栈见 `v0.34.0rc/README.md §3.6/§3.7`。
- 口径：容量态最终数字采用**错峰/静默**测法（两机并行实测互相干扰约 −12 tok/s）；code bench 波动大（205–244），109 中位 234.9（8 轮，7/8 ≥231）、110 中位 227.9（3/8 ≥230）；若按「step≈16.51 才 230」的换算口径，acc8 16.78/17.15 仍差 0.3–0.5ms。
- **第四轮（Round-5，2026-12-20）**：保留 DVA17 + 启用 vLLM 原生 KV offload（`--kv-offloading-size 128` → 16 GiB/rank，L1-only：只卸载 QSA-main 的 L1 800 块，L2 6702 留在 DVA host 层）。110 终态 C：offload 真实工作（reload CPU_to_GPU 184.287MB/req、`external_prefix_cache_hits` 1536/req、hash 一致）；prefix 内容容量 5,639,008 → 6,588,084 tokens（≈6.29×@1M，+16.9%）。caveats：F3 sizing 双计（1240→1491，有效 13.3→16GiB/rank）、acc +3.5ms（CPU load prefill 语义；AL 3.833≈基未退化）、bench essay −3.7%/code −6.2%、GSM50 49/50、GSM100 96/100；见 `v0.34.0rc/README.md §3.8`。

### 并发聚合吞吐（tok/s，512 token 输出）

| 并发 | **速度态** | **容量态** |
|---|---:|---:|
| c1 | 136.9 | **171** |
| c8 | 669.4 | **743** |
| c16 | 1,027.4 | **1,169** |
| c32 | 1,677 | **1,830** |

### KV 容量 / 显存

| 项 | **速度态** | **容量态（DVA17/mode6）** |
|---|---:|---:|
| **KV tokens** | 1,475,523 | **5,639,008** |
| **@1M 并发** | 1.407× | **5.378×** |
| KV blocks | 1,963 | 7,502（L1 HBM 800 + L2 Host DRAM 6,702） |
| L1 / L2 | 17.30 GiB HBM | L1 6.45 GiB（614K tok BF16 零拷贝）+ L2 16.87 GiB/卡（WHT-4bit 3.20×） |
| HBM KV 占用/卡 | — | 11.67 GiB（npu-smi 余 ~5.6 GB） |
| 宿主 hugepages | — | 138 GiB（70,656×2MB，`DVA_GB=17`/卡；DVA8 档 66 GiB） |
| **+ CPU offload tier（Round-5 C）** | — | **+949,076 tok @ 1240 chunks / 16 GiB per rank（名义；有效 13.3 GiB，F3 修后 1491/1.141M）**；L1-only（QSA-main b<800）；总 **6,588,084 tok ≈6.29×@1M** |

### 长上下文 / 极限压测（容量态）

| 测试 | 结果 |
|---|---|
| needle 131K | PASS，TTFT 10.4s |
| needle 262K | PASS，TTFT 18.2–22.7s |
| needle 920K（needle 位于 0.9，命中 L2 层） | **PASS**，TTFT 220s |
| **2×920K 并发**（1.84M active tokens） | **2/2 PASS**，wall 553s，HBM 余 ~5.5 GB |
| **32×131K 并发**（3.93M active tokens ≈3.75×1M，`max_num_seqs=32`） | **32/32 PASS**，wall 314s |

### 精度（W8A8，官方 baseline 对照）

| 数据集 | 速度态 | 容量态 | 参照 |
|---|---:|---:|---|
| GSM8K（50 题） / 100 题 | 49–50/50 | **50/50**；100 题 97–100/100 | — |
| **GPQA-Diamond**（198 题，thinking on，**不设 token 预算**，c8，temp0） | all-198 79.8%（158/198；20 个 1800s 超时）；**answered-only 88.8%（158/178）** | all-198 81.8%（162/198；12 个超时）；**answered-only 87.1%（162/186）** | 官方 Qwen4-35B-A3B GPQA-Diamond ≈ **86.9%**（EvalScope/模型卡口径） |

→ 两形态 answered-only 与官方 86.9% 在 ±5.5pp 噪声内一致：**无精度损失证据**（含 `ssm-bf16` 与 DVA 压缩 KV）。

### prefill TTFT（稳态，重复探针，cache_salt 唯一）

| prompt tokens | 速度态（C19 grid4096） | 容量态（DVA） |
|---|---:|---:|
| 44–219 | 0.13–0.16 s | 0.16–0.19 s |
| 359 | 0.146 s | 0.66 s |
| 1,032 | 0.273 s | — |
| 2,716 | 0.30 s | 1.36–1.65 s |
| 7,738 | 0.685 s | 0.74 s |
| 11,663 | 0.828 s | — |
| 29,961 | 2.53 s | 2.92 s |

- 速度态：≤4096 token 的 prompt 走 prefill 捕获（0.13–0.30s）；>4096 回退 eager（+0.05~0.44s 于旧配置）。
- 容量态：DVA 走 union gather→scratch，**≤4K 中短 prompt prefill 慢 4–6×** 是容量换取的主要代价。

### 稳定性

- 速度态：c8 soak 12min **344/344 ok**（477.1 tok/s 中位）；
- 容量态：c8 soak 30min **768/768 ok**（432.8 tok/s）；host hugepages 70,656 / Free 1,024 稳定；ERROR/Traceback 0。

---

## 两种形态差异（栈）

| | **速度态** | **容量态** |
|---|---|---|
| 基础 | 均为：PGO 镜像（CPython 3.12.13 PGO+LTO）+ vllm-ascend v0.34.0rc1 + 12 项源补丁（C3,C4,C5,C5b,C6,C7,C7b,C9,C10,C15,C17,C20）+ C19 `FULL_AND_PIECEWISE`+`max_prefill=4096` + `--mamba-ssm-cache-dtype bfloat16` + MTP5 + 1M/seqs32/block768/util0.88；**容量态另含第二轮 opt2 19 个补丁/资产（§3.6）+ 第三轮 5 个补丁/资产（§3.7：eager3、RG/shared catlass、TTFT T3）+ 第四轮 kvoff-c 4 补丁 + `--kv-offloading-size 128`（§3.8）** | 同左 |
| 额外 | — | DVA Phase-2b **DVA17/mode6**：`QWEN4_QSA_DVA_OFFLOAD=1`、`DVA_GB=17`、`HBM_BLOCKS=800`、`KV_MODE=6`（HYB_K4V4）、`GDN=864`、`PLE=512`、`SCRATCH_MB=640`；宿主 `vm.nr_hugepages=70656`；上游 `ShabbyWhineYear/qwen4-ascend-dva-kv` 的 15 源补丁 + plugin + AscendC kernels + shim |
| 适合 | 单流最快、短/中 prompt、低宿主内存占用 | 大 KV 容量、长上下文/高并发（32×131K） |
| 代价 | KV 仅 1.41×@1M | ≤4K prefill 慢 4–6×、需 138 GiB 宿主大页 + DVA 组件 |

---

## 版本指纹与硬件
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`（openEuler 24.03 SP4 / glibc 2.38 / Python 3.12.13 / torch 2.10.0 / torch_npu 2.10.0.post7 / vLLM 0.34.0 / vllm-ascend 0.34.0rc1 / CANN 9.3.0.P257）；PGO 版 `…-pgo`（libpython md5 `33d883bcc7210ea8ca34329f1c2f70f6`）。
- HDK：26.2.RC1（driver 26.2.rc1 / firmware 9.2.0.2.200）。
- 模型：Qwen4-35B-A3B W8A8 ModelSlim + **12-07 更新版新 MTP 头**（`quant_model_weights-00020-of-00020.safetensors` md5 `a58fa4744df41e612701ab38c66a9189`；旧头 md5 `5757d6f5…` 会使 AL 2.7、code/chat 慢 ~28%/17%）；1M 上下文。

## 快速开始
1. 读 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**（前置 → 速度态 → 容量态 → 验证 → 回滚 → 否证清单）；
   或直接 **一键部署**：`bash v0.34.0rc/deploy.sh --mode speed --ip <HOST_IP> --nic <NIC>` / `--mode capacity --qsa-src ./qwen4-ascend-dva-kv ...`。
2. 用 [`v0.34.0rc/configs/`](v0.34.0rc/configs/) 的 `start.sh` / `model.env.example` / `run_container.sh`（**IP 已脱敏为示例占位符**）；
   W8A8 权重的**量化配方**（msmodelslim 26.1.0 + adapter：`qwen4_w8a8.yaml` 等）见 [`v0.34.0rc/quantization/`](v0.34.0rc/quantization/)；
   [`v0.34.0rc/patches/`](v0.34.0rc/patches/) 是 12+1 个补丁脚本；[`v0.34.0rc/scripts/`](v0.34.0rc/scripts/) 是 bench / eval / smoke / 长上下文 / DVA 切换工具。
3. 改任何源码或配置后清 `torch_compile_cache` 再重启（否则编译缓存错配）；`available KV` 复算 `HBM_BLOCKS`（禁填 99999）。

## 已实测否证（不要重复试）
`enable_super_kernel=true` / `enable_static_kernel=true`（CANN TBE / aicore 异常）、`fused_mc2=2`（−8.9% 且 1M OOM）、
`--renderer-num-workers 8`（prefill 慢 3×）、grid8192、`weight_nz_mode=2`、`HCCL_ALGO=NHR_V1`、`OMP_PROC_BIND=true`、
MTP K7、DFlash2 Phase-1（AL 3.98、step 33.3ms）、C21/C22、**外部 DRAM KV 池叠加 DVA17（block-size 断言，不兼容）**等。
**第二轮 opt2 否证/回滚**（详见 `v0.34.0rc/README.md §3.6.4`）：QSA fused projection、H1a-F1 input_batch 融合、MTP fused norm+rope（D2 家族：108 parity 失败）、HC 部分融合、C2a（−0.075~−0.09 headroom）、C3、DVA gather v3、arm2 tpl、store×2、no-fill+gate、C17 prep fusion（−0.04）、MoE glue 合臂（−0.03）、index_share（GSM100 95/96）、**AL A1（num_spec 5→6：AL +6.9% 但 step +1.46ms → tok/s −1.0%）** 等。
**第三轮（Round-4）否证/回滚**（详见 `v0.34.0rc/README.md §3.7.4`）：DVA shrink_cast（−0.06）、GDN 融合包（C2a+prep+arm2，−0.005）、target lm_head int8、MTP two-stage bit-exact（neutral）、WO8-off（AL 无提升）、LIv2 自研（long-path 无解+行税）、GMM T1（scalar 削减）、HC_GEMV 冷态 NZ（−0.058）、mamba-align、DVA hoist 首版 no-op、TTFT T1/T2、上游 #25183 / #26755 等。

## 后续优化机会点
**230 tok/s 已于 109 达成（code 单流 bench 234.9，错峰口径）；110 227.9（差 2.1，≥230 3/8）。** 下一轮候选：
- 上游 vllm-ascend main P0/P1 剩余：`#26204`（union prefill metadata 跨层复用）、`#26964`（draft get_top_tokens）、`#26377`、`#26924`、`#24626`（CANN `union_sparse_gen`，op 已确认存在）、`#22538`（HC prefill rows≥512）、`#25143`（shared gate add）、`#25858`（零排序 top-k/top-p，**条件候选**：仅非-greedy 采样有收益，需先解 A2+CANN9.3 UB overflow）；
- DVA castonly headroom 0.055、LIv2 root-cause/asset、HC_GEMV int8 长线、GMM T1 专项（scalar 削减，1–2 天）；
- 战略选项：升级到 `v0.35.0rc` / upstream-port 分支（一次拿到 Qwen4Exp 完整系列，但需要重放 31+ 补丁）。
- 其它：KV fp8（被 GBSA dtype 检查阻塞，需 CANN）、DFlash2（需平台级 draft metadata in-graph）、static kernel（需 CANN 修复）、GPQA 评测 timeout/budget 口径等。

## 引用与声明（摘要）
- **ShabbyWhineYear/qwen4-ascend-dva-kv**（Apache-2.0，pin `1df3094b6993`）—— 容量态的 DVA 分层 KV（plugin/AscendC kernels/15 源补丁/shim）；**本仓库只引用并给出安装配置，不重分发其源码**。
- **CJYLZS/vllm-ascend-deepseek-v41-a2**（pin `6472993`）—— 外部 DRAM 前缀池（实测与 DVA 不兼容，不启用）等调研参考。
- **MiniMax-AI/MFlashKV**（DVA 思路来源）、**RadixArk/Qwen4-35B-A3B-Dflash2**（DFlash2 草稿模型，未启用）、**Qwen/Qwen4-35B-A3B**、**vLLM / vLLM-Ascend**、**GSM8K / GPQA** 数据集。
- 完整声明、许可证与脱敏说明见 [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)。

> **脱敏**：本仓库所有 IP（`192.0.2.x`）、网卡名（`eth0`）、主机名、路径均为示例占位符，不含任何真实环境地址或凭证。
