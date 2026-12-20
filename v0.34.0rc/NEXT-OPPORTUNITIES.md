# Qwen4-35B-A3B（W8A8）容量态 后续优化机会点（2026-12-21 Round-8 更新）

> 当前终态：**109 = start `66c1c279` + `Q4_QSA_COMPRESS_FAST=0`（S9）**；**110 = start `2bb4901f` + `F3V3=1` + config `c3386020` + plugin `d07d4aa4`**（C256 + F3-v3）。
> 110 CPU tier **3,153 chunks / 2,413,255 tokens / 274,824,560,640 B（pinned 31.994 GiB/rank）** → **总 8,052,263 tokens（7.68×@1M，+42.8%）**；两机 KV 5,639,008 / 7502 不变；**两机 gate ALL_OK**。
> 单流主判（code-only×8 中位 warm）：**109 234.2**（bench 228.7 交叉）/ **110 224.3**（bench 228.3 交叉）。
> 详情见 README.md §3.10–§3.12 与 `prof/ROUND8_CANDIDATES.md`、`prof/ROUND8_TRACE.md`。

## 1. Round-8 已完结
- **胜（KEEP）**：**109 S9**（`Q4_QSA_COMPRESS_FAST=0`；c8 +10–11%、prefill 0.565→0.186–0.192、**C8 Base 963 达标 969.1**、c1 中性）+ **110 F3-v3**（GDN 别名去重 → cpu tier 3153/2,413,255/274,824,560,640、pinned 31.994 GiB/rank、**总 8,052,263/+42.8%**；KV 不变；bench 228.3/code-only 224.3；GSM50 50/50、GSM100 97/100、needle PASS；acc 17.3/17.4；reload ✓；verify ALL_OK）。
- **否证/headroom**：A1+A2 DVA gather（c8 877/923 vs 964/960 否）、A4 union host fast（+2.9%/+3.9% 噪声内，revert）、#26204 pair（长 TTFT −0.7/−0.3% 仅、吞吐 −0.7–4.6% 否）、#22538 HC combine_norm 行复用（108 bitwise 全过；110 无改善、GSM50 48/50 否）、lean v2（224.7/223.7 无益）、109 rows-gate（229.7<234.2、227.2<228.7，revert）、**batch 32768/65536、async off 扫参（全否→保持 16384+async on）**、HC int8 v4/v5（headroom）、LIv2（headroom）、D1 CANN（dense 胜）、W8A8-GDN、GMM T1、K6/K7、#24952 P3、connector/offload 归因（**ABBA 判无显著回退；−8.8% 疑点收掉**，pin 排除）。
- **C-vs-ArmA ABBA（已跑；110 同窗）= 无显著回退**：A（F3-v3 offload ON）=code-only 219.3/233.0（均值 226.2）/bench 225.4/acc 17.35–17.45；B（ArmA 删 flag `1c54d2a5`）=212.1 冷/224.7（均值 218.4）/bench 224.9/acc 17.0–16.95 → bench −0.2%/acc +0.42ms（2.5%）/code-only +3.6%〔B1 冷拉低〕→ <±3–4%；**最终 gate 01:13 双 ALL_OK**。

## 2. 目标与剩余缺口
- **C1 coding 250 tok/s（绝对目标，109 主攻）**：主判 code-only×8 中位（warm）；**109 post-S9 234.2 → +6.8%**（bench 228.7 交叉 +9.3%）；**110 F3-v3 224.3 → +11.5%**（bench 228.3 交叉 +9.5%）。
  - C256 warm base 单跑 213.5 / bench 214.7（欠暖 209.3 作废）；**F3-v3 单跑 bench 228.3 ≈ ArmA 227.5 → 「C 固定开销 −8.8%」归因降级为噪声/待 ABBA**。
  - **无 HC 下限** 109 238–242 / 110 229–236（HC int8 已否）。
- **C4/C8**：**109 c8 ≥963 已达成（969.1）**；**110 改可达口径：相对 C256 ~962 提升约 +2.5–5%（≈985–1010）为可达目标；不对 1058（+9.8%）硬性**；chat 不设硬性（AL≈2.9 vs code 3.8–3.9）；如实记「trace 无 −0.3–0.7ms 单一 decode 短项」。
- **110 CPU offload**：F3-v3 后 cpu tier 3,153 / 2,413,255（pinned 31.994 GiB/rank）；KV 5,639,008/7502 不变。

## 3. 剩余候选（按期望/可行性）
| # | 机会 | 预估/证据 | 备注 |
|---|---|---|---|
| 1 | **routeA host 微项**（gdnqsa 审计） | real −6–13ms TTFT（C1 +0.3–0.6%、C4/C8 +0.6–1.5%）；trace 佐证 prefill host `aten::item` 106ms(c4)/32(c8) | **等 apply sha；未 A/B** |
| 2 | **扫参剩余**：`max_num_seqs=16`（conc≤8 预期 no-op）、`cudagraph_capture_sizes` bs=4/8（需源确认默认 capture 尺寸） | batch 32768/65536、async off 已否 → 保持 16384+async on | config-only；逐项 A/B |
| 3 | **prefix-retention**（GPU 可命中不释放/仅压力 store；长 prompt 免 CPU load 0.3s/2 chunks） | 长 ctx/C8 复用省 0.1–0.4s TTFT；C1 44tok 无收益 | 设计/策略；需 reload 验证 |
| 4 | **上游小项**：`#26047`（QSA MRoPE INT64 gather）、`#25235`（spec replay per-layer block tables，小修复/正确性）、`#25143`（shared gate add ~0.05–0.1ms）、`#24626`（CANN union_sparse_gen；op 已验）、`#26924`（QSA RoPE gather） | 合计 ~0.2–0.4ms + TTFT | 108 评估→逐项 A/B；#25183/#26755/#24952 否/P3 |
| 5 | **#27093 gated**（persistent 2D-tiled QSA/MRoPE/GBSA/HC；rows≥32/64） | C4+ prefill 改善（上游 qsa_rmsnorm 4.4–4.6×/pack 5.8–17×）；C1/C2 prefill 负 → 需 gated | P2；mergeable=false，需 rebase |
| 6 | **长线**：**HC GEMV bs≥4 走 MatMulV2**（trace 实证 c8 down 1.61+up 1.08ms/step；M-tile≥32 GEMV/bf16 tile）；MoE 行税（c8 6.72ms/step）；GDN recurrent 行税；GDN/QSA AscendC 重写；v0.35 升级/upstream-port | 大 | 多日/战略；本轮不做 |
| 7 | **F3-v3 C1 复核**（双跑/同窗）、110 GSM100 97/100 复核（GSM50 50/50） | — | 门禁跟踪 |
| 8 | 其它：KV fp8（GBSA dtype 阻塞，需 CANN）、DFlash2、static kernel、GPQA timeout/budget 口径 | — | 平台/长线 |

## 4. 已实测否证（勿重做）
- 速度态已下架；外部 DRAM KV 池×DVA17（不兼容）；DVA-off+offload（B 判负）；DVA L2 复用（重写 DVA，不做）；DVA GB=16 仅 15.88GiB（用 `QWEN4_QSA_DVA_MAX_BLOCKS=7154` 才精确 16.00GiB）；F3「2983」误算（已更正；F3-v3 3153/2,413,255 为终值）。
- Round-4/5/6/7/8：**A1+A2 DVA gather**（877/923 c8 否）、**A4 union host fast**（噪声 revert）、**#26204 pair**（否）、**#22538**（110 无改善）、**lean v2**（无益）、**109 rows-gate**（229.7<234.2，revert）、**batch 32768/65536、async off**（全否→保持 16384+async on）、**HC_GEMV int8 v1–v5**（NoneType/Dynamo/M-tile=32/fallback 慢/rows6 慢 → headroom）、**W8A8-GDN overlay**（+1.06–1.66ms 慢）、**GMM T1**、**K6/K7**、**#24952**（P3）、**D1 dense 胜（CANN c4 −4~−6%/c8 −2~−5%）**、**LIv2 短折叠**（单流 0%/c8 噪声，3 gate bug → headroom）、**connector/offload 固定开销**（ABBA 无显著回退；−8.8% 疑点收掉；pin 排除；Python 0.15–0.16ms/step）、mamba-align、MTP two-stage、target lmhead int8、WO8-off、HC_GEMV NZ、#25183/#26755、#25857、#26683、#27090、C21/C22、super/static kernel、fused_mc2=2、renderer8、grid8192、weight_nz_mode=2、HCCL NHR_V1、OMP_PROC_BIND 等。

## 5. 口径/纪律
- **C1 主判 = code-only×8 中位（warm，≥8 轮，code prompt 单流 512 tok）**；bench.py code r1–r8（弃 r1）中位交叉；C4/C8 = 512tok burst warm（c1/c2/c4/c8/c16）。
- warm 协议：restart+75s+3×512tok；acc 弃前 2 轮；reload/长请求后 warm≥2–3min；记 decode_time/drafts/AL/tps。
- 噪声：code-only×8 ±8%、bench ±3–5%；结论须同窗/ABBA+多轮中位；单（跑）不作定论。
- 单变量/错峰/静默；负→revert→gate ALL_OK；容量臂须 KV/pinned/config_info/reload 全过 + 单流不劣化 + GSM/needle/verify。
- trace：`prof/ROUND8_TRACE.md`（profiled 加性放大；用相对份额/次数/shape）；108 只读；改源码/配置后清 `torch_compile_cache` 再 restart；只 `docker restart` 不重建容器。
