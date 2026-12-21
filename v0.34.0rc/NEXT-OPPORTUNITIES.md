# Qwen4-35B-A3B（W8A8）后续优化机会点（2026-12-21 Round-12 更新）

> 当前终态（Round-11）：**110 = start `1bbb3f48` + plugin `be5ca6dc`**；**109 = start `0c8fe17d` + plugin `92fe0e8e`**（同栈：routeA v3 + HC_BS4 + HC glue v2 + GDN norm tpT2 + gather v3 + **#27093 rmsnorm persistent（+boot hook）** + **M6 RG/proj rows17–64** + **M5 MoE GMM1-TL** + up-tune 中性）。双机 gate ALL_OK。
> 容量：110 KV 5,639,008/7502 + CPU tier **4,730/3,620,266（384GiB；pinned 48 GiB/rank）→ 总 9,259,274（8.83×@1M）**；109 KV 5,639,008/7502 + CPU 2,413,255（总 8,052,263）。
> 吞吐（终态窗）：**C1 code-only×8：109 [224.3,234.3,230.0]（bench 229.1）/ 110 [222.5,222.3,223.1]（bench 216.4）**；**c4/c8：110 624.2/1014.7；109 625–633/1012–1029**；**#27093 TTFT 8K 0.8885s（−15%）**；probe c8 decode_step 26.68（110）/26.75（109）、c4 22.34/22.46。
> 详情见 README.md §3.10–§3.15 与 `prof/ROUND11_REPORT_AK_DRAFT.md`、`prof/ROUND11_CANDIDATES.md`、`prof/ROUND11_CODE_ASSETS.md`。

## 1. Round-10 / Round-11 已完结
- **Round-10（吞吐）KEEP**：109 R10 栈（`7c6c297e`；c4 +5–9%/c8 +4–5%；C1 ≈229–230）+ 110 行税包（`7e9ca5c6`/`be5ca6dc`；c4 +6.1%/c8 +6.7%）。
- **Round-11（吞吐第二波）KEEP**：**#27093**（`qsa_rmsnorm_mrope` persistent；rows-gate `num_reqs≥2 & rows≥64`；**TTFT 8K −15%**；boot hook `31e016a4` 解决 P1b `_restore()` 重置 qsa）、**M6**（RG gate/proj catlass rows 17–64；**c4/c8 decode −0.23/−0.29ms**；两 SO 统一 superset `a165dd20`）、**M5**（MoE GMM1-TL；**110 c4 624/c8 1015；109 c4 625–633/c8 1012–1029**）、**up-tune**（中性）。
- **Round-11 判负**：M1 事故（gate_add；GSM 0%/needle FAIL）、LIv2 短折叠（needle 131K FAIL：chunk 级 seq_lens gate 误开）、retention v2、M6 首版 fallback（aiv_probe 同名；已修）、#25143（SP-only no-op；适配后置）、A4（neutral→DVA host 关）、c1-int8（冷测≈bf16→撤销）。
- **更早**：CJ-5 NO-GO、HC combine #22538 headroom、GDN recurrent optimal、K5 取消、CJ-8、#27093 全量 P2、S4a/S4b 不排。

## 2. 缺口（冲 250 / +20%）
- **C1 250**：109 224–234（≈229；需 +7–12%）；110 222–223（需 +12–13%）。
- **C4/C8 +20%**：110 c4 624→720（需 +15%）、c8 1015→1210（需 +19%）；109 c4 ~629→725、c8 ~1021→1210。**需 +15–18% → 组合/长线**。

## 3. Round-12 候选（按优先级）
| # | 机会 | 预估 | 备注 |
|---|---|---|---|
| **P0-1** | **CJ-3 `MULTISTREAM_SHARED_EXPERT=1`** | 每步 **−1.3~−4.6%**（CJYLZS） | 与 fused_mc2 互斥；108/审计→110 A/B；C1/C4/C8 均可能；门禁全 |
| **P0-2** | **MoE 行税残余（GMM2/GMM1 后续）** | c8 MoE 6.72ms 剩余（GMM2 1.11→?；routing/unpermute/gating 等）；估 −0.5–1.5ms | moeopt 108→A/B；M5 已改 GMM1（W13 lists）；GMM2 仍单 tensor |
| **P1-1** | **#25143 适配版 gate_add** | rows6 −7µs/call；C1 +~1.3%、c4/c8 +0.8–0.9%（估算） | **需 allow SP-only + P1 tail 接 routed + gate_is_sigmoid**；5 文件 rebase 9 hunks；HC 部分（hc.py/hc_fused）未动；M1 事故教训（Dynamo 路径）；cannop-qsa+cannop-hc 合 patch |
| **P1-2** | **LIv2 短折叠修复版** | 108 NPUGraph 4.48× L512 → **C1 ~+2.0–2.1%、c8 ~+1.2%** | **修法**：hint 用总长上界（positions/logical_positions/compressed seq_lens host）非 chunk；gate 判**可见压缩组数 ≤512 + 长 ctx 显式拒绝**；108 含 chunked prefill 长 ctx + 实机 needle 131K + gated 日志；Order B short→routeA v3→hint；3 件套 apply `417aea0a`/短折叠 `35ed9909`（需修 hint） |
| **P1-3** | **#24626 pair（USG+META_CACHE）** | 108 原型 USG graph 192.7µs、10-layer 1.93ms；TTFT/长 prefill 1–2ms | pair apply v2 `877a1288`/mock `39c35e9b`；base plugin be5ca6dc/gbsa ee8767c0→`eaba210b`/`6bd7d955`；env META_CACHE=1+SPARSE_GEN=1；低优先（cannop-dva 主）；`<import>` 已去 |
| **P1-4** | **lean v2（6caac988）**（headroom 重评） / **扫参剩余**（max_num_seqs=16 no-op、cudagraph bs4/8、chunked prefill、scheduling） | lean +0.6–0.8% C1 理论；扫参未知 | 110/109 config-only A/B |
| **P1-5** | **HC 残余**（combine_norm 等；HC c8 3.24ms：combine_norm 1.25/gate_mix 1.14/silu 0.72） | −0.3–0.8ms c8 | cannop-hc 108→A/B；#22538 rowwise 否/带宽受限 |
| **P2-1** | **AL/spec 研究**（AL code 3.79–3.90/chat 2.9；K5 最优；K6/K7/MTP two-stage/target lmhead int8 已否；draft_lmhead 0.78 c8） | — | 需新算法思路 |
| **P2-2** | **长线**：QSA/GDN AscendC 重写、long-vis dense（4.1ms@vis2048）、CJ-4 BREAKABLE_CUDAGRAPH、CJ-2、v0.35 升级、#27093 更多子项（全量 rebase 5/6 冲突→P2） | 大 | 多日/战略 |
| — | 已否/headroom：M1（事故）、LIv2 短折叠（未修）、retention v2、A4、c1-int8、CJ-5、HC combine #22538、GDN recurrent、K5、CJ-8、up-tune（中性）、lean R8、batch 32768/65536/async off、D1 CANN、W8A8-GDN、GMM T1、K6/K7、#24952 P3、GB34/K1-512/H2/H3b/H3c/S1e、短折叠 3 件套（needle FAIL 版） | — | — |

## 4. 口径/纪律
- **C1 主判 = code-only×8 中位（warm，≥8 轮，code prompt 单流 512 tok）**；bench r1–r8（弃 r1）中位交叉；C4/C8 = 512tok burst warm（c1/c2/c4/c8/c16）；**同窗 warm base 对账**。
- warm 协议：restart+75s+3×512tok；acc 弃前 2 轮；reload/长请求后 warm≥2–3min；记 decode_time/drafts/AL/tps/prefill_s。
- **门禁**：C1 不劣化 + c4/c8 正 + GSM50/100 + **needle 131K 必过** + safety + verify + reload + **Dynamo/Traceback/ERROR=0**；负→revert→gate ALL_OK。
- **Dynamo 纪律**：opaque custom-op Python 内无 traced reader；模块级 env/`__import__("os")` 门控；compile-boundary smoke。
- **SO 加载纪律**：多 py 用 `spec_from_file_location` 加载不同 SO **不得同名**（或统一同一 SO）。
- **P1b 重置纪律**：`apply_p1b_v034.py` 每次 boot `_restore()` 重置 qsa.py → #27093 用 boot hook（start.sh P1b 行后自动 `--apply`）+ `--status` 双 patched 校验。
- **seq_lens 口径**：chunked prefill 下 `seq_lens_cpu` 是 chunk 级 → gate 必须用总长上界（positions/logical_positions/compressed seq_lens host）+ 可见压缩组数 ≤512 + 长 ctx 拒绝。
- rows-gate 保 C1；bitwise eq=True + NPUGraph replay eq 门禁；108 微基准→E2E 兑现率；108 临时容器 用后清理；单变量/错峰/静默；108 只读；110/109 owner=infra2。
