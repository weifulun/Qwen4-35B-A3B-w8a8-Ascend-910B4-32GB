# Qwen4-35B-A3B（W8A8）后续优化机会点（2026-12-21 Round-11 更新）

> 当前终态（Round-10）：**109 = start `7c6c297e`（R10 栈：routeA v3+gather v3+GDN norm tpT2+HC_BS4+HC glue v2）**；**110 = start `7e9ca5c6` + plugin `be5ca6dc`（行税包终态；A4 已回退）**。
> 容量：110 KV 5,639,008/7502 + CPU tier **4,730/3,620,266（384GiB；pinned 48 GiB/rank）→ 总 9,259,274（8.83×@1M）**；109 KV 5,639,008/7502 + CPU 2,413,255（总 8,052,263）；两机 gate ALL_OK。
> 吞吐（同窗 warm）：**C1 code-only×8：109 ≈229–230 / 110 217–228**（bench 109 220.7–228.5 / 110 222.3）；**C4/C8：109 c4 585–628（+5–9% vs base 556–579）/ c8 992–1016（+4–5% vs 950–967）；110 c4 597.3（+6.1% base）/ c8 1000.75（+6.7% base）**。
> 详情见 README.md §3.10–§3.14 与 `prof/ROUND10_CANDIDATES.md §1–§33`、`prof/ROUND10_REPORT_AJ_DRAFT.md`、`prof/ROUND11_CANDIDATES.md`。

## 1. Round-9 / Round-10 已完结
- **Round-9（容量）**：**K1-384（+15%；总 9,259,274）KEEP（CPU tier 上限 384）** + **S1 源码级池右尺寸 KEEP**（GDN768/PLE288/scratch192·448）；判负：K1-512、GB34（达预期 14,334,532→用户判 L2 低价值撤回归档）、H2 L1 1300/1250、H3b/H3c、S1e auto-L1 → **L1↑ 线关闭**；K5 压缩/格式取消；CJ-8 否。
- **Round-10（吞吐）KEEP**：**109 R10 栈**（routeA v3+gather v3+GDN norm tpT2+HC_BS4+HC glue v2；c4 +5–9%/c8 +4–5%；C1 ≈229–230）；**110 行税包终态**（复合臂 routeA v3+HC_BS4 + 行税包 HC glue v2+GDN norm+gather v3；c4 +6.1%/c8 +6.7%）。
- **否证/headroom**：CJ-5 TP_SHARD_QLI **NO-GO**（单 call ~680µs 固定开销）；A4 **neutral → 回退（DVA host 线关闭）**；HC combine #22538（headroom）；GDN recurrent tiling 最优；routeA v3 hit-but-small-gain（headroom）；retention v2b 低优先；#27093 P2；S4a/S4b 不排。

## 2. 缺口（冲 250 / +20%）
- **C1 250**：109 ≈229–230（需 +8–9%）；110 217–228（需 +10–15%）；**短中期组合 +6–12%（近似可达/边界）**。
- **C4/C8 +20%**：109 c4 ~600→720 / c8 ~1003→1204；110 c4 597→716 / c8 1001→1201；**短窗 +6–16%（C4）/ +7–18%（C8）→ 差 4–14%/2–13% → +20% 需长线**。
- 建议 **R10 续 → R11 两阶段**；每臂 C1 code-only×8 不劣化 + GSM/needle/safety/verify + 负→revert→gate。

## 3. Round-11 候选（按 ms/step → %）
| # | 机会 | 预估 | 备注 |
|---|---|---|---|
| **P0-1** | **c1 HC catlass tune**（cannop-hc） | **−0.3–0.5ms/+2–3% C1** | c1 HC_GEMV hc_catlass 2.01ms（1.03+0.98）+hc_sm 0.53；candB c1 path 不变；108 rows{6,24,48}→110/109 A/B |
| **P0-2** | **MoE 行税 kernel**（moeopt） | **+2–4% C8 / +1–2% C4 / +1–3% C1**（c8 6.72ms：GMM-SwiGLU 2.23/GMM-WNz 1.11/routing 0.83/unpermute 0.63/gating 0.475/gate_mul 0.40） | 新方案（GMM T1 已否）；108→A/B |
| **P0-3** | **CJ-3 `MULTISTREAM_SHARED_EXPERT=1`** | **+1.3–4.6%/步**（CJYLZS） | 与 fused_mc2 互斥；108/审计→110 A/B |
| **P0-4** | **上游小项**：#25143 gate_add **0.05–0.1ms/C1 +0.3–0.6%**；#24626/#26204 union_sparse_gen+meta **3–5ms/chunk（1–2ms TTFT；op 已有；mock 69d0bf54）**；#27040 子块 **1–5ms TTFT（中–高）**；#26924；#25671 ≤0.1ms；#27039 ≈0 | 合计 0.2–0.4ms + TTFT | 108 评估→按收益排 A/B |
| **P1-1** | **HC 残余行税**（combine_norm 等） | c8 HC 3.24ms（combine_norm 1.25/gate_mix 1.14/silu 0.72）；glue v2 已采纳；新方案 −0.3–0.8ms | cannop-hc 108→A/B |
| **P1-2** | **#27093 gated 可行性**（cannop-qsa 预研：diff 1018+/96−/7 文件；A2 ✓；rebase 5/6 冲突〔hardware_profile/split_qkv/gbsa/hc/qsa〕；**qsa_rmsnorm_mrope clean**；C1 回归根因=PR 未 gate qsa_rmsnorm+split_qkv；**建议仅 qsa_rmsnorm_mrope 单子项 cherry-pick+108 微测；全量 NO-GO/P2**） | 全量 C4/C8 +2–4%；单子项待测 | rows-gate `num_reqs≥2 & rows≥64`（env Q4_QSA_27093_MIN_ROWS） |
| **P1-3** | **LIv2**：减 calls/step（draft 复用 ~−0.13ms trace）+短折叠（0.37–0.46ms 理论，需 108 NPUGraph real micro）+metadata cache（已做） | −0.1–0.5ms | 需 108 real micro（微测证固定开销主导） |
| **P1-4** | **QSA c4/c8 剩余 ~0.2–0.4ms**：compress/#27093；dense fusion（cannop-dva 0.10–0.25ms）；proj 0 | 小项 | 逐项评估 |
| **P1-5** | **lean v2（6caac988）**（headroom 重评）/ **扫参剩余**（max_num_seqs=16 no-op、cudagraph bs4/8、chunked prefill、scheduling） | lean +0.6–0.8% C1 理论；扫参未知 | 110/109 config-only A/B |
| **P2** | **CJ-2 `NUM_GPU_BLOCKS_OVERRIDE`**（稳定编译）/ **CJ-4 BREAKABLE_CUDAGRAPH** / **retention v2b**（低优先/挂窗；apply 7566bc15）/ cudagraph bs4/8 / spec·AL 研究 / 长线 QSA-GDN 重写 / v0.35 | — | — |

## 4. 已实测否证（勿重做）
- **Round-9/10**：K1-512、GB34（撤）、H2 1300/1250、H3b batched 8192、H3c graph 2048、S1e auto-L1 842（L1↑ 线关闭）、K5 压缩/格式（取消）、CJ-8 外部池（DVA17 不兼容）、**CJ-5 TP_SHARD_QLI NO-GO**、**A4 neutral（DVA host 线关闭）**、HC combine #22538（headroom）、GDN recurrent tiling（最优）、routeA v3（hit-but-small-gain）、retention v2b（低优先）、#27093 全量（P2/NO-GO）、S4a/S4b（不排）。
- **更早**：A1+A2 DVA gather（877/923 c8 否）、lean v2（R8 无益）、batch 32768/65536/async off、#22538、HC_GEMV int8 v1–v5（headroom）、W8A8-GDN overlay（+1.06–1.66ms 慢）、GMM T1、K6/K7、#24952 P3、D1 dense 胜（CANN c4 −4~−6%/c8 −2~−5%）、LIv2 自研、connector/offload 归因（ABBA 无显著回退）、mamba-align、MTP two-stage、target lmhead int8、WO8-off、HC_GEMV NZ、#25183/#26755、#25857、#26683、#27090、C21/C22、super/static kernel、fused_mc2=2、renderer8、grid8192、weight_nz_mode=2、HCCL NHR_V1、OMP_PROC_BIND 等。

## 5. 口径/纪律
- **C1 主判 = code-only×8 中位（warm，≥8 轮，code prompt 单流 512 tok）**；bench.py code r1–r8（弃 r1）中位交叉；C4/C8 = 512tok burst warm（c1/c2/c4/c8/c16）；**同窗 warm base 对账**（跨窗/单跑会偏高）。
- warm 协议：restart+75s+3×512tok；acc 弃前 2 轮；reload/长请求后 warm≥2–3min；记 decode_time/drafts/AL/tps/prefill_s。
- 理论收益须扣 graph/async 隐藏与 eager sync/launch 不可叠加（routeA 11→1 真命中但 +~2.3%）；微基准→E2E 兑现率；热权重上界近似。
- 单变量/错峰/静默；负→revert→gate ALL_OK；rows<8 gated 保 C1；bitwise eq=True 门禁；108 微测用临时容器（现有镜像/sleep infinity/1 空闲卡/不碰旧部署/用后清理）。
- 108 只读；110/109 owner=infra2。
