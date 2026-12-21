# Qwen4-35B-A3B（W8A8）· 8×Ascend 910B4 · vllm-ascend v0.34.0rc1

在**单机 8×Ascend 910B4 32GB**（A2）上拉起 `Qwen4-35B-A3B` W8A8（ModelSlim 量化，含 MTP 头）的 vLLM 服务（**容量态**，真机实测）：

- **QSA DVA 分层 KV**（L1 HBM BF16 热层 + L2 Host DRAM WHT-4bit 压缩层）：KV 容量 **5.38×1M**、32×131K 并发；
- **vLLM 原生 KV offload**（`--kv-offloading-size 256` = 32 GiB/rank，L1-only：只卸载 QSA-main 的 L1 800 块）：前缀内容容量 **7,537,925 tokens（≈7.19×1M，+33.7%）**；
- **Round-8 F3-v3（GDN 别名去重）** → CPU tier **3,153 chunks / 2,413,255 tokens（pinned 31.994 GiB/rank）**、**总 8,052,263 tokens（7.68×1M，+42.8%）**；
- **Round-9（容量）**：`--kv-offloading-size 384`（CPU tier **4,730/3,620,266**；pinned 48GiB/rank；**总 9,259,274 / +15%**）+ **S1 源码级池右尺寸**（GDN 768/PLE 288/scratch 192·448）；L1↑ 扩容线（1300/1250/auto）实测 c8 −5~−11% → 关闭。
- **Round-10（吞吐）**：**109 R10 栈（`7c6c297e`：routeA v3+gather v3+GDN norm tpT2+HC_BS4+HC glue v2）**：C1 code-only×8 **≈229–230**（同窗 base 229.3；未达 250）；**c4 +5–9% / c8 +4–5%**；**110 行税包终态（`7e9ca5c6`/plugin `be5ca6dc`）**：C1 217–228 / bench 222.3 / **c4 +6.1% / c8 +6.7%**；两机 gate ALL_OK。
- **Round-11（吞吐第二波）**：**110 `1bbb3f48` / 109 `0c8fe17d`**；**KEEP：#27093（qsa_rmsnorm_mrope persistent；TTFT 8K −15%）+ M6（c4/c8 decode −0.23/−0.29ms）+ M5（MoE GMM1-TL：110 c4 624/c8 1015；109 c4 625–633/c8 1012–1029）+ up-tune 中性**；判负：M1 事故、LIv2 短折叠 needle FAIL、retention v2、M6 首版 fallback、#25143 暂停、A4；**两机 gate ALL_OK；C1 250 / C4/C8 +20% 仍未达**。
- **Round-12（夜间复审：TP2 翻案 KEEP + compress + pair + HC R12；三机终态）**：**110 `896cee61` / 109 `aa9e0ecd` / 108 `e68ed359`**（三机 gate ALL_OK；110/108=TP2+compress(+pair)；109=TP2+pair+compress）；**KEEP：TP2**（110 A-B-A：Δ c1 −0.12/c4 −0.52/c8 −0.39ms；conc c4 +2.4%/c8 +4.3%；+0.6% C1）、**compress MIN_ROWS=24**（三机；probe c4 −0.56~−0.67/c8 −0.32~−0.42ms）、**pair**（TTFT 2K −21%；109 bench +2.7%）、**HC R12**（c8 +2.4–2.6%；probe c4 −0.39~−0.41ms）；判负/归档：CJ-3（c4 −11%/c8 −11%）、短折叠（capture-frozen）、TP-partial 旧版、M1、C-only/A、lean-64、dense fusion、A4、CJ-5、gather v4、retention v2b、straggler、HC R14（int8/AscendC）、R13-E（neutral）；**host 归因 P0-0**：sample_tokens 5.5–6.5ms（wall 86%）/run_fullgraph×2 0.90–1.10/Rejection 1.26–1.50/compute_logits 0.75–0.95；trace 确认 M5 TensorList/pair/gather v3（−29%）/dense（−12%）；**comm 36%=skew 勿立项**；**缺口 C1 110 +12–13%/109 +7–12%、c4 +7–14%、c8 +7–12% → +20% 长线**。

> 完整复现步骤见 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**；配置/补丁/脚本在 [`v0.34.0rc/`](v0.34.0rc/)
> 外部仓库引用与许可声明见 [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)；

---

## 性能数据

**硬件/配置**：单机 8× Ascend 910B4 32GB（A2），TP8 + EP8，W8A8 + **MTP spec5**，`MAX_MODEL_LEN=1048576`、
`MAX_NUM_SEQS=32`、`BLOCK_SIZE=768`、`GPU_MEM_UTIL=0.88`、`--mamba-ssm-cache-dtype bfloat16`、
C19 `FULL_AND_PIECEWISE` + `max_prefill_cudagraph_capture_tokens=4096`。
口径：`temperature=0`、thinking 关闭、512 token 输出；bench r1 丢弃、r2–r6 取中位；全部为真机实测。

### 单流吞吐（tok/s）

| 负载 | **容量态**（DVA17/mode6 + offload 256） |
|---|---:|
| essay（散文） | **107–126**（Round-8 波动） |
| code（代码） | **221–222**（110 TP2 终态 code-only×8）/ **~230**（109 TP2+compress；bench 234.8 pair） |
| chat（对话） | **163–176** |

- 投机接受长度 AL **3.86–3.90**、step **16.78–17.16 ms**（MTP5）；TTFT44 warm **132 ms（109）/ 142 ms（110）**。
- **容量态第二轮（opt2）**：step 21.23/21.07 → 17.51 / 17.73–17.76 ms；**第三轮（Round-4）**：eager 尾 3 项（G5b+tpl_fast+no-fill）+ RG/shared catlass 小 GEMM + TTFT T3 → **109 step 16.781/16.787、code 单流 bench 234.9 tok/s**；110 step 17.15/17.16、code 227.9。补丁/栈见 `v0.34.0rc/README.md §3.6/§3.7`。
- 口径：最终数字采用**错峰/静默**测法（两机并行实测互相干扰约 −12 tok/s）；code bench 波动大（205–244），109 中位 234.9（8 轮，7/8 ≥231）、110 中位 227.9（3/8 ≥230）。
- **第四轮（Round-5）**：保留 DVA17 + 启用 vLLM 原生 KV offload（L1-only；`--kv-offloading-size 128` → 16 GiB/rank）→ reload 一致、`external_prefix_cache_hits` 1536/req；**第五轮（Round-6）**：`--kv-offloading-size 256`（**32 GiB/rank**）+ connector fastpath（A1/A2/A3）；**clean warm acc 17.25/17.45 🗲 base（109 16.99）**、decode-step 16.93；+3.5ms 成因已定位（冷瞬态 ~2ms 测量口径 + connector 真开销 1.5–2ms，fastpath 修）；方法学：acc/bench 门禁须 warmup（health 后 60–90s；reload 后 ≥2–3min；弃前 2 轮；decode_time/drafts 交叉）。见 `v0.34.0rc/README.md §3.8/§3.9`。
- **第六轮（Round-7）**：**109 S9 修复** —— `export Q4_QSA_COMPRESS_FAST=0`（fast compress kernel 在 prefill 大 rows 反退化：c8 prefill 0.565→0.186–0.192 s/req）→ **109 conc code c8 959–979（+10–11%）→ C8 Base 963 达标**；c1 中性。否证/headroom：HC_GEMV int8（v1–v4 E2E 负）、W8A8-GDN overlay（反慢）、GMM T1、K6/K7、#24952 P3、D1 dense 胜（CANN 慢）、LIv2（单流 0%）、connector/offload C1 +1.5–3% 归因（pin 排除、Python 0.15–0.16ms/step）；见 `v0.34.0rc/README.md §3.10`。

### 并发聚合吞吐（tok/s，512 token 输出）

| 并发 | **容量态** |
|---|---:|
| c1 | **171** |
| c8 | **743** |
| c16 | **1,169** |
| c32 | **1,830** |

### KV 容量 / 显存

| 项 | **容量态（DVA17/mode6 + offload 256）** |
|---|---:|
| **KV tokens（DVA 池）** | **5,639,008** |
| **@1M 并发** | **5.378×** |
| KV blocks | 7,502（L1 HBM 800 + L2 Host DRAM 6,702） |
| L1 / L2 | L1 6.45 GiB（614K tok BF16 零拷贝）+ L2 16.87 GiB/卡（WHT-4bit 3.20×） |
| HBM KV 占用/卡 | 11.67 GiB（npu-smi 余 ~5.6 GB） |
| 宿主 hugepages | 138 GiB（70,656×2MB，`DVA_GB=17`/卡） |
| **+ CPU offload tier（Round-6）** | **1,898,917 tokens / 2481 chunks / 274,785,239,040 B（名义 32 GiB/rank；实际 pinned 25.17 GiB/rank）**；L1-only（QSA-main b<800） |
| **+ CPU offload tier（Round-9；K1-384 + S1；KEEP）** | **4,730 chunks / 3,620,266 tokens / 412,280,422,400 B（384GiB；pinned 48 GiB/rank；S1 GDN768/PLE288/scratch 192·448 释放 HBM）**；L1-only；KV 5,639,008/7502 不变 |
| **前缀内容容量合计（110）** | **9,259,274 tokens（≈8.83×@1M，+15% vs R8 8,052,263；+72% vs R6）**（109 S9 = 8,052,263） |

### 长上下文 / 极限压测（容量态）

| 测试 | 结果 |
|---|---|
| needle 131K | PASS，TTFT 10.4s |
| needle 262K | PASS，TTFT 18.2–22.7s |
| needle 920K（needle 位于 0.9，命中 L2 层） | **PASS**，TTFT 220s |
| **2×920K 并发**（1.84M active tokens） | **2/2 PASS**，wall 553s，HBM 余 ~5.5 GB |
| **32×131K 并发**（3.93M active tokens ≈3.75×1M，`max_num_seqs=32`） | **32/32 PASS**，wall 314s |

### 精度（W8A8，官方 baseline 对照）

| 数据集 | 容量态 | 参照 |
|---|---:|---|
| GSM8K（50 题） / 100 题 | **50/50**；100 题 97–100/100（Round-6 亦称 49/50 & 96/100 flaky） | — |
| **GPQA-Diamond**（198 题，thinking on，**不设 token 预算**，c8，temp0） | all-198 81.8%（162/198，12 个超时）；**answered-only 87.1%（162/186）** | 官方 Qwen4-35B-A3B GPQA-Diamond ≈ **86.9%**（EvalScope/模型卡口径） |

→ answered-only 与官方 86.9% 在 ±5.5pp 噪声内一致：**无精度损失证据**（含 `ssm-bf16` 与 DVA 压缩 KV）。

### prefill TTFT（稳态，重复探针，cache_salt 唯一）

| prompt tokens | 容量态（DVA） |
|---|---:|
| 44 | 0.132–0.142 s（round-4 T3 后 warm；旧 0.159） |
| 219 | 0.19 s |
| 359 | 0.66 s |
| 2,728 | 1.36–1.65 s |
| 7,738 | 0.74 s |
| 29,961 | 2.92 s |

- 容量态：DVA 走 union gather→scratch，**≤4K 中短 prompt prefill 慢 4–6×** 是容量换取的主要代价。

### 稳定性

- 容量态：c8 soak 30min **768/768 ok**（432.8 tok/s）；host hugepages 70,656 / Free 1,024 稳定；ERROR/Traceback 0；
- Round-6 256GB：MemTotal 2010GiB、MemAvailable 1435GiB；138GiB hugepages + 256GiB pinned，无 OOM/swap/ERROR。

---

## 部署栈（容量态）

- 基础：PGO 镜像（CPython 3.12.13 PGO+LTO）+ vllm-ascend v0.34.0rc1 + 12 项源补丁（C3,C4,C5,C5b,C6,C7,C7b,C9,C10,C15,C17,C20）+ C19 `FULL_AND_PIECEWISE`+`max_prefill=4096` + `--mamba-ssm-cache-dtype bfloat16` + MTP5 + 1M/seqs32/block768/util0.88；
- 第二轮 opt2 19 个补丁/资产（§3.6）+ 第三轮 5 个（§3.7：eager3、RG/shared catlass、TTFT T3）+ 第四轮 kvoff-c 4 个 + fastpath 2 个 + `--kv-offloading-size 256`（§3.8/§3.9）；
- **DVA Phase-2b DVA17/mode6**：`QWEN4_QSA_DVA_OFFLOAD=1`、`DVA_GB=17`、`HBM_BLOCKS=800`、`KV_MODE=6`（HYB_K4V4）、`GDN=864`、`PLE=512`、`SCRATCH_MB=640`；宿主 `vm.nr_hugepages=70656`；上游 `ShabbyWhineYear/qwen4-ascend-dva-kv` 的 15 源补丁 + plugin + AscendC kernels + shim；
- **vLLM 原生 KV offload**（L1-only）：`--kv-offloading-size 256`、`AscendOffloadingConnector`；QSA-main L1 800 块（b<800）；补丁：plugin/config/connector/scheduler + fastpath（见 §3.8/§3.9）。

---

## 版本指纹与硬件
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`（openEuler 24.03 SP4 / glibc 2.38 / Python 3.12.13 / torch 2.10.0 / torch_npu 2.10.0.post7 / vLLM 0.34.0 / vllm-ascend 0.34.0rc1 / CANN 9.3.0.P257）；PGO 版 `…-pgo`（libpython md5 `33d883bcc7210ea8ca34329f1c2f70f6`）。
- HDK：26.2.RC1（driver 26.2.rc1 / firmware 9.2.0.2.200）。
- 模型：Qwen4-35B-A3B W8A8 ModelSlim + **12-07 更新版新 MTP 头**（`quant_model_weights-00020-of-00020.safetensors` md5 `a58fa4744df41e612701ab38c66a9189`；旧头 md5 `5757d6f5…` 会使 AL 2.7、code/chat 慢 ~28%/17%）；1M 上下文。

## 快速开始
1. 读 **[`v0.34.0rc/README.md`](v0.34.0rc/README.md)**（前置 → 基础栈 → DVA 分层 KV → native KV offload → 验证 → 回滚 → 否证清单）；
   或直接 **一键部署**：`bash v0.34.0rc/deploy.sh --mode capacity --qsa-src ./qwen4-ascend-dva-kv --ip <HOST_IP> --nic <NIC>`。
2. 用 [`v0.34.0rc/configs/capacity/`](v0.34.0rc/configs/capacity/) 的 `start.sh` / `model.env.example` / `run_container.sh`（**IP 已脱敏为示例占位符**）；
   W8A8 权重的**量化配方**（msmodelslim 26.1.0 + adapter：`qwen4_w8a8.yaml` 等）见 [`v0.34.0rc/quantization/`](v0.34.0rc/quantization/)；
   [`v0.34.0rc/patches/`](v0.34.0rc/patches/) 是补丁脚本；[`v0.34.0rc/scripts/`](v0.34.0rc/scripts/) 是 bench / eval / smoke / 长上下文 / DVA 切换工具。
3. 改任何源码或配置后清 `torch_compile_cache` 再重启（否则编译缓存错配）；`available KV` 复算 `HBM_BLOCKS`（禁填 99999）。

## 已实测否证（不要重复试）
`enable_super_kernel=true` / `enable_static_kernel=true`（CANN TBE / aicore 异常）、`fused_mc2=2`（−8.9% 且 1M OOM）、
`--renderer-num-workers 8`（prefill 慢 3×）、grid8192、`weight_nz_mode=2`、`HCCL_ALGO=NHR_V1`、`OMP_PROC_BIND=true`、
MTP K7、DFlash2 Phase-1（AL 3.98、step 33.3ms）、C21/C22、**外部 DRAM KV 池叠加 DVA17（block-size 断言，不兼容）**等。
**第二轮 opt2 否证/回滚**（详见 `v0.34.0rc/README.md §3.6.4`）：QSA fused projection、H1a-F1 input_batch 融合、MTP fused norm+rope（D2 家族：108 parity 失败）、HC 部分融合、C2a（−0.075~−0.09 headroom）、C3、DVA gather v3、arm2 tpl、store×2、no-fill+gate、C17 prep fusion（−0.04）、MoE glue 合臂（−0.03）、index_share（GSM100 95/96）、**AL A1（num_spec 5→6：AL +6.9% 但 step +1.46ms → tok/s −1.0%）** 等。
**第三轮（Round-4）否证/回滚**（详见 `v0.34.0rc/README.md §3.7.4`）：DVA shrink_cast（−0.06）、GDN 融合包（C2a+prep+arm2，−0.005）、target lm_head int8、MTP two-stage bit-exact（neutral）、WO8-off（AL 无提升）、LIv2 自研（long-path 无解+行税）、GMM T1（scalar 削减）、HC_GEMV 冷态 NZ（−0.058）、mamba-align、DVA hoist 首版 no-op、TTFT T1/T2、上游 #25183 / #26755 等。
**第四/五轮（Round-5/6）否证/回滚**（详见 `v0.34.0rc/README.md §3.8.4/§3.9`）：DVA-off + native offload（B：acc +2.87ms、容量 −54% → 判负）、外部 KV 池 × DVA17（不兼容）、DVA L2 复用为 offload 池（重写 DVA，不做）、`QWEN4_QSA_DVA_GB=16` 只到 15.88GiB（用 `QWEN4_QSA_DVA_MAX_BLOCKS=7154` 才是精确 16.00GiB）；F3「2983」为 2-chunk 总÷2 的误算（2481/1,898,917 正确；Mamba 仅末 chunk）。
- **第六轮（Round-7）否证/回滚**（详见 `v0.34.0rc/README.md §3.10`）：**HC_GEMV int8**（108 micro −0.55ms 潜力，E2E v1–v4 四连坑后 v4 仍负：bench 213.1、c4 −5%、c8 −10% → 回退 headroom）、**W8A8-GDN overlay**（实测 +1.06–1.66ms 变慢，非 −1.6ms）、**GMM T1**、**K6/K7**、**#24952**（P3）、**D1 dense vs CANN GBSA**（dense 胜，CANN c4 −4~−6%/c8 −2~−5%）、**LIv2 短折叠**（单流 0%/c8 +2.5% 噪声，hint 需总长 gate）、**connector/offload 固定开销**（C1-only +1.5–3%；pin 排除；Python 0.15–0.16ms/step；余在 NPU/同步 → headroom）。
- **第七轮（Round-8）否证/headroom**（详见 `v0.34.0rc/README.md §3.12`）：**A1+A2 DVA gather**（conc c8 877/923 vs 964/960，否）、**A4 union host fast**（+2.9%/+3.9% 噪声内、无同口径 TTFT 基线，revert）、**#26204 pair**（长 TTFT −0.7/−0.3% 仅、吞吐 −0.7–4.6%，否）、**#22538 HC combine_norm 行复用**（108 bitwise 全过；110 无改善、GSM50 48/50，否）、**lean v2**（224.7/223.7 无益）、**109 rows-gate fast compress**（229.7<234.2、227.2<228.7，revert）、**batch 32768**（code-only 217.6，−3–4%，回 16384）、**batch 65536**（bench 223.2/code-only 215.9，回）、**async off**（221.7/223.3，回；保持 async on）、**HC int8 v5**（rows6 +0.78µs 慢/rows24 −2.63/rows32+6.4 → headroom）、**LIv2**（headroom）、**D1 CANN**（dense 胜）。

- **第八/九轮（Round-9/10）否证/headroom**（详见 `v0.34.0rc/README.md §3.13/§3.14`）：**K1-512**（C1 −2.5~−4%/bench −7~−8%；CPU tier 上限 384）、**GB34**（DVA_GB34→14,334,532；用户判 L2 低价值→撤）、**H2 L1 1300/1250**（c8 −5~−11%）、**H3b batched 8192**、**H3c graph 2048**、**S1e auto-L1 842**（c8 −8.5~−11%）→ **L1↑ 线关闭**、**K5 压缩/格式取消**、**CJ-8 外部池否**（DVA17 不兼容）、**CJ-5 TP_SHARD_QLI NO-GO**（单 call ~680µs 固定开销）、**A4**（TTFT neutral→DVA host 线关闭）、**HC combine #22538**（headroom）、**GDN recurrent tiling**（最优）、**routeA v3**（hit-but-small-gain）、**retention v2b**（低优先）、**#27093**（P2）、**S4a/S4b**（不排）。

- **第十一轮（Round-12）否证/headroom**（详见 `v0.34.0rc/README.md §3.16`）：**CJ-3**（c4 −11.1%/c8 −11.3%；+RG=0 否）、**短折叠**（capture-frozen→needle FAIL；归档/device 动态长线）、**TP-partial 旧版**（SP/SEDP/TP1 归档；TP2 翻案 KEEP）、**M1**（Dynamo 侧信道事故）、**C-only/A**（C determinism fail/A 待重设计）、**lean-64**（neutral）、**dense fusion**（vis≥556 慢）、**A4**（neutral→DVA host 关闭）、**CJ-5**（NO-GO）、**gather v4**（~0）、**retention v2b**（reload-only）、**straggler**（不立项）、**HC R14**（int8 关账/AscendC 慢于 Triton→headroom/MT-split 不采纳）、**R13-E**（neutral，hot 未冷兑现；教训 GEMV 冷测）、**#27093 全量**（P2）。

## 后续优化机会点（Round-12 终态后 → Round-13）
- **Round-13（冲 250/+20%）**：**host 归因 P0-0 削减**（v5 `run_fullgraph` build/resolve 缓存 0.90–1.10ms/步 最大单项；Rejection verify 融合/减 launch 1.26–1.50；compute_logits v5 pad 索引缓存 0.75–0.95）、**AL/spec K4/K6 probe**（K4 净 step 估 −0.45~−1.0ms〔−2.8~−3.8%〕；tok_per_step ≥K5×0.99 且 step −2.5–3.5% → C1 +2.5–3%）、**GDN recurrent 重写**（c8 −0.3–0.6ms/+1.1–2.2%）、**HC AscendC cn/gm**（1h gate ≤8µs@48；−0.3–0.5ms c4/c8）、**#27093 子项**（pack/GBSA prep/HC combine；compress 已 KEEP）、**pair multi-req**（proto PASS；TTFT 1–2% 上限低优）、**retention v2b**（reload-only 低优）、**短折叠 device 动态重设计**、②d host-tiling override（长线）、M4 长线、AL/spec 建模。
- **缺口**：**C1 250 未达**（110 ~221–222 / 109 ~230 → 需 +12–13% / +7–12%）；**C4/C8 +20% 未达**（110 c4 633 / c8 1051；109 c4 618 / c8 1043；需 +7–14% / +7–12%）→ **+20% 需长线**。
- **已否/headroom（R12）**：CJ-3（含 +RG=0）、短折叠（capture-frozen）、TP-partial 旧版（SP/SEDP/TP1）、M1 事故、C-only（determinism fail）/A（待重设计）、lean-64、dense fusion（vis≥556 慢）、A4、CJ-5 NO-GO、gather v4 ~0、retention v2b（reload-only）、straggler 不立项、HC R14（int8 关账/AscendC 原型慢于 Triton→headroom/MT-split 不采纳）、R13-E neutral（hot 未冷兑现）、#27093 全量 P2。
- **数据**：`prof/ROUND12_TRACE.md`（c1/c8 kernel、comm skew、host 归因）；`prof/ROUND12_CANDIDATES.md §1–§22`；`prof/ROUND12_REPORT_AL_DRAFT.md`；`gdnqsa/ROUND12_NEGATIVE_REVISIT.md`。
- 其它：KV fp8（GBSA dtype 阻塞；需 CANN）、DFlash2、static kernel、GPQA timeout/budget 口径等。

## 引用与声明（摘要）
- **ShabbyWhineYear/qwen4-ascend-dva-kv**（Apache-2.0，pin `1df3094b6993`）—— 容量态的 DVA 分层 KV（plugin/AscendC kernels/15 源补丁/shim）；**本仓库只引用并给出安装配置，不重分发其源码**。
- **CJYLZS/vllm-ascend-deepseek-v41-a2**（pin `6472993`）—— 外部 DRAM 前缀池（实测与 DVA 不兼容，不启用）等调研参考。
- **MiniMax-AI/MFlashKV**（DVA 思路来源）、**RadixArk/Qwen4-35B-A3B-Dflash2**（DFlash2 草稿模型，未启用）、**Qwen/Qwen4-35B-A3B**、**vLLM / vLLM-Ascend**、**GSM8K / GPQA** 数据集。
- 完整声明、许可证与脱敏说明见 [`v0.34.0rc/THIRD_PARTY_NOTICES.md`](v0.34.0rc/THIRD_PARTY_NOTICES.md)。

> **脱敏**：本仓库所有 IP（`192.0.2.x`）、网卡名（`eth0`）、主机名、路径均为示例占位符，不含任何真实环境地址或凭证。
