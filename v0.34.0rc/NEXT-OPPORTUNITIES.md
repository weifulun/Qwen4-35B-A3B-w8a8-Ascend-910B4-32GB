# Qwen4-35B-A3B（W8A8）后续优化机会点（2026-12-22 Round-13 更新）

> 当前终态（Round-13 八 KEEP：A1-graph v3 + R13-E v3 + M4' v2b + G-A + PLE v3 + GDN B + rope fuse v4.1 + rope-full fusion + quiet logs；三机同步完成）：**110 = start `0a1ccf34`** / **109 = start `eb219d42`** / **108 = start `047d1c91`**；三机 **qsa.py `78428db8`（rope-full；rope hook 序 fuse 123 < full 124 < exec 125）** / mamba_hybrid `850e4ce4` + short_conv_attn `c0cb0345` + gdn_recurr_ops `379b888c` / td `30240e3c`/se `a1bb6d7e`/m4 `2531486a`/model_state `41ef7e4f`/default `389007cf`/cu `cbbacea8`/mr `4c43a390`/li `7c98a41b`/qi `10b2d686`；quiet QCV=1；model.env 不变；**gate `gate_r13_ROPE_FULL_0305.txt`（336 行 FAIL 0）**；C16 108 1407.1 / 110 1512.4 / 109 1448.7 ok32。
> 容量：110 KV 5,639,008/7502 + CPU tier **4,730/3,620,266（384GiB；pinned 48 GiB/rank）→ 总 9,259,274（8.83×@1M）**；109 KV 5,639,008/7502 + CPU 2,413,255（总 8,052,263）。
> 吞吐：**C1 code-only×8：110 TP2 med [221.5,222.5,222.0]（+0.6% vs base）/ 109 ~230（bench 234.8 pair）**；**c4/c8：110 TP2 conc 632.9/1051.2（+2.4%/+4.3%）、compress probe 22.30/26.38；109 pair 618.45/1043.35、compress 21.90/26.36**；#27093 TTFT 8K 0.8885s（−15%）；pair TTFT 2K −21%。
> 详情见 README.md §3.10–§3.16、`prof/ROUND12_REPORT_AL_DRAFT.md`、`prof/ROUND12_TRACE.md`、`prof/ROUND12_CANDIDATES.md`、`prof/ROUND12_CODE_ASSETS.md`、`gdnqsa/ROUND12_NEGATIVE_REVISIT.md`。

## 1. Round-11 / Round-12 已完结
- **Round-11（吞吐）KEEP**：#27093（qsa_rmsnorm_mrope；TTFT 8K −15%）、M6（c4/c8 decode −0.23/−0.29ms）、M5（MoE GMM1-TL；c4 624/c8 1015）、up-tune 中性。
- **Round-12（夜间/复审）KEEP**：**TP2**（#25143 gate_add 适配版；复审翻案：110 A-B-A Δ c1 −0.12/c4 −0.52/c8 −0.39ms；conc c4 +2.4%/c8 +4.3%；三机）；**compress MIN_ROWS=24**（三机；probe c4 −0.56~−0.67/c8 −0.32~−0.42ms）；**pair**（TTFT 2K −21%；109 sync bench +2.7%）；**HC R12**（c8 +2.4–2.6%）。
- **Round-13（长线；进行中）第八 KEEP**：**rope-full fusion**（QSA rope cache gather+mrope merge 单 kernel；apply `cf2b5486`；qsa.py `78428db8`；rope-fuse apply `42f90e44` hook 序 v5 修；EQ bitwise 全 True+full_calls=91 full_err=None；108 c4 −0.04~−0.17/c8 −0.19~−0.21/c16 +7–9%/c1≈；110 c1 +0.05 噪声；C16 1407.1/1512.4/1448.7 ok32；gate `gate_r13_ROPE_FULL_0305.txt` FAIL 0）。
- **Round-13（长线；进行中）第七 KEEP**：**rope fuse v4.1**（QSA rope 簇融合；apply `270ff911`；qsa.py `d18a5ead`；EQ bitwise 全 True+maxdiff=0+T=512 fallback exact+fused_calls=262；eager 363.2→fused 244.4µs/call；probe c1 −0.05~−0.12/r7 −0.06~−0.08；C16 1504.8/1501.4/1499.6 ok32；gate `gate_r13_ROPE4_0144.txt` FAIL 0）。
- **Round-13（长线；进行中）第六 KEEP**：**GDN B**（proto1k host-tiling auto SO；apply `20fb7311`→so `379b888c`；C16 agg 1536.2→1571.8 +2.3%/ok32 32/32；c4 conc16 decode_step 21.91→21.05 −3.9%；GSM100 99/100；verify ALL_OK；108 首测正 → KEEP）。
- **Round-13（长线；进行中）第五 KEEP**：**PLE v3**（PLE fast build ①+②+share-align；apply `7c088273`；short_conv_attn `c0cb0345`；probe c1 15.05/15.10（−0.2~−0.35 vs G-A）/c8 25.84/25.63（−0.3~−0.8）；GSM100 98/100；gate `gate_r13_PLEv3_1919.txt` FAIL 0）。
- **Round-13（长线；进行中）第四 KEEP**：**G-A**（GDN leader/follower metadata reuse；apply `28c4a883`；mamba_hybrid `850e4ce4`；GDN 0.47–0.54ms −0.65–0.70；part_fol=2/cnt 150→50；GSM100 100/100&96/100；TTFT44 −15.4/−14.8ms 显著；gate `gate_r13_GA_1109.txt` FAIL 0）。
- **Round-13（长线；进行中）第三 KEEP**：**M4' v2b**（MoE unperm+gate_add 融合 gather；apply `aece5161`；probe c4 −0.59/c8 −0.26/c1 −0.12；fused trace 确证 `_q4_m4_unperm_gate_kernel` 44–45/步、`MoeTokenUnpermute` 消失；v1 判负→v2 判正 KEEP 三机）。
- **Round-13（长线；进行中）第二 KEEP**：**R13-E v3**（short-fold 双桶图 D1；apply `ff4cbb1b`；engaged rows=48/24/6×24；108 c1 −0.13~−0.15ms/code-only +1.2%；110 c1 −0.11/code-only +1.2%；109 c1 −0.54/c4 −0.22/c8 −0.46；KEEP 三机）；**M4' 三合一判负归档**。
- **Round-13（长线；进行中）首 KEEP**：**A1-graph v3**（lm_head compute_logits 入 ACLGraph，仅 rows=6 图；apply `fd8d8506`；108 c1 −0.77~−0.80ms/code-only +3–4%；110 c1 −0.53ms/code-only +5–8%；109 c1 ≈；c4/c8 中性；三机 GSM50 48–50/50、GSM100 97–99/100、needle/safety/verify/KV ✓）。
- **Round-12 判负/归档**：CJ-3（c4 −11%/c8 −11%；+RG=0 否）、短折叠（capture-frozen→归档/device 动态）、TP-partial 旧版（SP/SEDP/TP1）、M1、C-only/A、lean-64、dense fusion（vis≥556 慢）、A4、CJ-5 NO-GO、gather v4 ~0、retention v2b（reload-only）、straggler 不立项、HC R14（int8 关账/AscendC 慢于 Triton→headroom/MT-split 不采纳）、R13-E neutral（hot 未冷兑现；GEMV 冷测）、#27093 全量 P2。
- **更早**：CJ-5、HC combine #22538、GDN recurrent tiling 最优、K5 取消、CJ-8、S4a/S4b 不排；R8/R9/R10 否证见 §3.10–§3.15。

## 2. 缺口（冲 250 / +20%）
- **C1 250**：110 ~221–222（需 +12–13%）；109 ~230（需 +7–12%）。
- **C4/C8 +20%**：110 c4 633→676（+7%）、c8 1051→1125（+7%）；109 c4 618→705（+14%）、c8 1043→1163（+12%）。
- **主方向（R12 host 归因）**：**sample_tokens 5.5–6.5ms/步 ≈ exec 10.8 + sample 5.8 ≈ wall 19.4 的 86%（host 接近关键路径）**；`sample 2.2–2.7`（compute_logits 0.75–0.95；Rejection 1.26–1.50〔verify_chunks 0.88–1.03 = rejection_sample 0.56–0.75（6 launch+~12 new_empty）+余 0.24〕）；`spec.propose 1.9–2.3`（**run_fullgraph×2 0.90–1.10 最大单项**）；`AsyncOutput.get_output 14–29ms`=copy_event.synchronize（含 device compute ~18.5ms；非纯 host）。

## 3. Round-13 候选（按优先级；ms/步）
| # | 机会 | 预估 | 备注 |
|---|---|---|---|
| **P0-0** | ~~`enable_batch_sharded_sampling`~~ **已归档（首测未兑现；不入库）**：skip_gather 生效（省 all-gather 0.4–0.5ms）但 **NPU 无 pynccl → all_to_all_vocab_shards 走 torch.distributed HCCL ≈ all_gather 快路 → 抵消（净 c1/c4≈0）**；c1 num_reqs=1 → owner rank 全量 1 req（Rejection 1.3ms 无 1/8 分摊）；c8 1/8 分摊 −0.2ms 被抵消 → 预期不成立；apply `f31fc681` 资产保留；原：**runtime upstream=amd** → patch amd `Qwen4ExpForCausalLM`（`343cf5ce`→`fee996f4`）加 `compute_logits_local=logits_processor(lm_head,hidden,skip_gather=True)` + `AscendQwen4ExpForCausalLM`（`7b896b1a`→`8d13df10`）override；NPUModelRunner.sample override 不绕开（lmhead_tp_enable False）；blockers 无；apply `f31fc681`/mock `ac6d3621` ALL_OK | **预期 −1.2–1.5ms/步→C1 +7–10%** | SOP 交 infra2（apply→mock→restart→health→日志→GSM50 probe→GSM100/needle/safety/verify/AL/greedy determinism×2/logprobs→probe c1/c4/c8+r7+code-only×8 同窗→正→110→109；负→revert）；**风险=all_to_all_vocab_shards→all_to_all_single（HCCL 8-rank 未验证）+MTP spec+batch-sharder 未经验→异常即 revert**；若成→REPORT 末段/R13 首项+CODE_ASSETS |
| **P0-1** | ~~v5 host：`run_fullgraph` build/resolve 缓存~~ **撤销**（v5 探针：run_fullgraph 0.96–1.21ms/步 = `_graph_replay` 0.75–0.98〔2×ACL replay host launch + update_full_graph_params，固有/语义必需〕+ build 0.15–0.17；resolve_tasks/update 未触发；上限 0.08–0.15） | **无（候选撤销）** | cannop-dva；已拆解 |
| **P0-2** | **Rejection verify 链融合/减 launch**（`_verify_chunks` 0.88–1.03 → `rejection_sample` 0.56–0.75=6 launch+~12 new_empty；余 0.24；v5 实测 Rejection 1.27–1.54） | **~0.5–0.9ms/步**（A-v2 安全子集 5 buffer 估 0.05–0.12 低优） | 108 微测→110；determinism identical 非可靠门禁→语义/数值+fresh-vs-fresh CTRL |
| **P0-3** | **compute_logits 0.75–0.98（下一主攻）**：`lmhead_tp_enable`≈0.00–0.01 疑 False、`lmhead_tp_pad_rows` 未调用 → 路径=`hidden_states[logits_indices]` gather + `model_state.compute_sample_logits`→`model.compute_logits`（v5b/静态拆内部） | **0.75–0.98ms/步**（潜在最大 host 单项） | cannop-dva；v5b 探针待 108 slot |
| **P0-4** | **AL/spec K4/K5/K6 probe**（config-only `num_speculative_tokens` 5→4/6；成本模型 spec.propose ~2.0ms/步@K5≈0.4ms/draft token；verify 行税 0.0554ms/T-row；K4 净 step 估 c1 −0.45~−0.55/c4 −0.62~−0.72/c8 −0.85~−1.0ms〔−2.8~−3.8%〕） | **C1 +2.5–3%（若 tok_per_step ≥K5×0.99 且 step −2.5–3.5%）** | 108 probe（GSM50 probe 先；GSM/needle/AL 门禁）；K6 step↑ 需被 tok_per_step↑ 覆盖 |
| **P1-1** | **GDN recurrent 重写**（AscendC 长线；tiling 已最优） | **c8 −0.3–0.6ms（+1.1–2.2%）/c4 −0.2–0.4/c1 −0.1–0.2** | cannop-gdn 长线；UB 紧/多日 |
| **P1-2** | **HC AscendC cn/gm 换实现 → ② 关闭**（AIV cn2 1h gate FAIL：rows48 10.81→15.42 +4.61〔rel 2e-7〕/rows24 +2.53/rows6 +2.26；bdim 20/40 更差；per-row V_S/MTE3 同步+ReduceSum 串行） | 无（headroom 关闭） | cannop-hc；需底流水重写（>1h、ROI 低） |
| **P1-3** | **#27093 子项**（compress 已 KEEP；pack/GBSA prep/HC combine 补 rebase；rows-gate） | 0.2–0.5ms→C4/C8 +1–2%；C1 0 | cannop-qsa；hunk 冲突>1–2h→放弃 |
| **P1-4** | **pair multi-req USG proto**（REQS=[512×4] rows=2048；变长需 CPU-visible metadata） | TTFT ~1–2% 上限（低优） | proto PASS；cannop-dva |
| **P2** | **retention v2b**（reload-only 低优）/ **短折叠 device 动态重设计**（only-eager/prefill 或 kernel mask）/ **②d GMM1 TL host-tiling override**（潜在 −0.1~0.3ms，长线）/ **M4 长线** / **AL spec 建模** / **AsyncOutput D2H sync**（非纯 host） | — | 低优先/长线 |

## 4. 已否/headroom（勿重复；R8–R12）
- **MegaMoe（C4-0）**：EP2 micro 无代表性（910B4 8 卡 full-mesh；EP2≠EP8）→ 判否撤销、待 EP8 重测 → **EP8 8 卡重测完成仍否/归档**（`d18e642d`；graph T6 267.0/T24 289.8/T48 321.0µs/call vs routed 93/163 → 慢 2.9×/2.0×；mega c1 11.86/c8 14.25ms/步 vs 被替代 2.83/4.55 → net +9.0/+9.7ms/步更差；根因 op fixed≈258µs/call）。
- **R12**：batch-sharded sampling（首测未兑现；无 pynccl→HCCL all_to_all 抵消；c1 无分摊）、pack（micro 归档）、CJ-3（含+RG=0）、短折叠（v2 no-op/v3 needle FAIL/capture-frozen）、TP-partial 旧版（SP/SEDP/TP1）、M1、C-only（determinism fail）/A（待重设计）、lean-64、dense fusion（vis≥556 慢）、A4、CJ-5 NO-GO、gather v4 ~0、retention v2b（reload-only）、straggler（不立项）、HC R14（int8 关账/AscendC 慢→headroom/MT-split 不采纳）、R13-E（neutral；hot 未冷兑现）、#27093 全量（P2）、AL K5→K4 旧估（−0.6ms 作废→−0.055–0.06ms） 。
- **更早**：K1-512/GB34/H2/H3b/H3c/S1e、K5 取消、CJ-8、HC combine #22538、GDN recurrent tiling、gating/routing/unpermute、GMM2 TL、GMM1 TL 常量/L2/UB 预载、batch 32768/65536/async off、D1 CANN、W8A8-GDN、GMM T1、K6/K7、#24952 P3、lean R8、up-tune（中性）、M6 首版 fallback（已修）、H3b/H3c 等。

## 5. 口径/纪律
- **C1 主判 = code-only×8 中位（warm，≥8 轮，code prompt 单流 512 tok）**；bench r1–r8（弃 r1）中位交叉；C4/C8 = 512tok burst warm；**同窗 warm base 对账**；**A-B-A 反漂移**（TP2 教训）。
- **门禁**：C1 不劣化 + c4/c8 正 + GSM50/100 + **needle 131K 必过** + safety + verify + reload + Dynamo/Traceback/ERROR=0；负→revert→gate ALL_OK；**determinism identical=True**（host C-only 教训）。
- **SOP**：measure→health 200 稳定→safety/verify→最后才 restart/revert（SP 乱值=窗口编排干扰教训）；108 诊断窗/临时容器 用后清理；单变量/错峰/静默。
- **Dynamo/图纪律**：opaque custom-op Python 内无 traced reader；模块级 env/`__import__("os")` 门控；**NPUGraph decode capture 冻结 host Python gate → host gate 不能随 replay 变（device 动态/kernel mask 或 only-eager）**；aiv_probe 同名→统一 superset SO；P1b `_restore()` 重置→boot hook；chunk 级 seq_lens→总长上界。
- **运行日志静默**：`apply_q4_quiet_logs.py`（`91af4fe7`）非 debug 态静默 `[q4-*]` print + logger（`Q4_DEBUG_LOG=1` 恢复；verify_state OK）；**三机 v2 已生效、`q4_total=0`**；`gate_r13_quietv2_1340.txt` FAIL 0 三段 ALL_OK（含 `quiet-log sitecustomize (Q4_DEBUG_LOG off)` 校验）；gate_check 加 quiet-log 检查。
- **C16 门禁（即刻生效）**：每臂记 aggregate_tps/per_req_tps/AL/decode_step/prefill_s；判定 C16 不退化 vs 同窗 base（−1–2% 内）；gate_check 加 C16 校验行；KEEP 资产 README §3.x 数据/门禁须含 C16。
- **性能测量纪律**：**GEMV tiling 一律冷测（N distinct 权重）**（R13-E 教训）；**profile 态 wall/host/comm 膨胀 ~3×→用非 profile step 交叉**；**multi-rank export 才可信（comm 36%=skew 伪影）**；同窗 base 必须；108 诊断窗 phase/per-op 探针（[q4-host-phase]/host_op_probe/样本子探针）。
- 108/110/109 owner=infra2；hidden/trace 数据在 `prof/raw/r12_*/`。
