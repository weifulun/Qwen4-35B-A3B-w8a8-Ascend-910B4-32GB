# Qwen4-35B-A3B（W8A8）容量态 后续优化机会点（2026-12-20 Round-7 更新）

> 当前终态：109 = start `66c1c279` + `Q4_QSA_COMPRESS_FAST=0`（S9：c8 +10–11%、C8 Base 达标）；110 = start `89bbc3c3`（C256 终态，Round-6）。
> 详情见 README.md §3.6–§3.10 与 `prof/ROUND7_*`。

## 1. Round-7 已完结
- **109 S9（胜）**：`export Q4_QSA_COMPRESS_FAST=0`（fast compress kernel 在 prefill 大 rows 反退化）→ 109 c8 prefill 0.565→0.19 s/req、**conc c8 959–979（+10–11%）**、C8 Base 963 达标；c1 中性；code-only×8 234.2（bench 228.7）。
- **否证/headroom**：HC_GEMV int8（v1–v4 全负）、W8A8-GDN overlay、GMM T1、K6/K7、#24952 P3、D1 dense 胜（CANN 慢）、LIv2（单流 0%）、connector/offload 固定开销 C1-only +1.5–3%（pin 排除；Python 0.15–0.16ms/step；余在 NPU/同步）、lean v2。

## 2. 本轮目标与剩余缺口
- **C1 coding 250 tok/s**：主判 code-only×8 中位（warm）；109 = 234.2 → **+6.8%**；110 C256 bench 218.3 交叉（+14.5%）。
- **C4/C8**：109 c8 ≥963 **已达**（969.1）；110 c8 ≥1058 需 trace rows 大项（现 ~962，现实 +2.5–5%）；chat 按 chat 数据重定（AL≈2.9 vs code 3.8–3.9）。
- **CPU offload 容量**：DVA 5,639,008（5.38×@1M）+ CPU tier 1,898,917 → 7,537,925（7.19×@1M，+33.7%）不变。

## 3. 剩余候选（按期望/可行性）
| # | 机会 | 预估/证据 | 备注 |
|---|---|---|---|
| 1 | **trace decode 微项**（bs1/4/8 分桶） | −0.3–0.7ms/step（+1.8–4%） | 109/110 trace 未采；prof2 清单已备 |
| 2 | **A1+A2 DVA gather**（merge c15c5864） | c4 +0.7–1.0%、c8 +0.8–1.1%；c1 −0.12ms | 等 110 窗 |
| 3 | **A4 DVA union host**（c8f30d1a） | TTFT −1~3ms（C1 all-L1）/ −10–20ms（一般/L2/长/C4-C8） | 等窗 |
| 4 | **rows-gated fast compress**（`Q4_QSA_COMPRESS_FAST_MAX_ROWS=128`；apply 74b1c2f3 / qsa v2 20a1ecab） | 保 c1 收益 + 修 c8；108 16/16 bit-eq | 109 A/B 未做 |
| 5 | **HC_GEMV int8 重做** | rows>32 fallback 改走原 `_hc_catlass`（勿自写 bf16 链）；108 rows 矩阵必测 | headroom |
| 6 | **110 c8**：trace rows 大项 / #27093 gated（rows≥32/64） | +2–4%（C4/C8 gated） | P1/P2 |
| 7 | **109 调度扫参**（max_num_batched_tokens/max_num_seqs/cudagraph sizes/async） | 未知 | 未做 |
| 8 | 上游小项：`#27040` PLE history gather、`#25671` PLE prep、`#27039` MTP draft comm 残余、`#26204` union prefill metadata（长 TTFT）、`#22538` HC prefill rows≥512 | +0.2–0.4ms 合计 | 逐项评估 |
| 9 | F3-v3（GDN alias 去重）→ 3153 chunks/2,413,255 tokens/31.99GiB/总 8,052,263（+42.8%） | 容量 | 下窗 |
| 10 | **prefix-retention**（长 prompt 重复，免 CPU load 0.3s/2 chunks）、**reload 后 2–3min 恢复期** | 长 ctx/C8 | 下窗 |
| 11 | **战略**：`v0.35.0rc` 升级 / upstream-port；KV fp8（GBSA dtype 阻塞）；DFlash2（需平台）；GPQA timeout/budget | — | 长线 |

## 4. 已实测否证（勿重做）
- 速度态已下架；外部 DRAM KV 池×DVA17（不兼容）；DVA-off+offload（B 判负）；DVA L2 复用（重写 DVA，不做）。
- Round-4/5/6/7：W8A8-GDN overlay（+1.06–1.66ms 慢）；GMM T1；K6/K7；MTP two-stage；target lmhead int8；WO8-off；LIv2 自研；HC_GEMV NZ；mamba-align；#25183/#26755；D1 CANN GBSA（dense 胜）；HC_GEMV int8 v1–v4（E2E 负）；LIv2 短折叠（单流 0%）；connector/offload 固定开销（+1.5–3% C1-only）；
- 平台否证：super/static kernel、fused_mc2=2、renderer8、grid8192、weight_nz_mode=2、HCCL NHR_V1、OMP_PROC_BIND、C21/C22 等（见 §3.6.4/§3.7.4/§3.8.4/§3.10.3）。

## 5. 口径/纪律
- C1 主判 = **code-only×8 中位（warm，≥8 轮）**；bench.py code r1–r8（弃 r1）中位交叉；C4/C8 = 512tok burst warm（c1/c2/c4/c8/c16）。
- warm 协议：health 后 warm 60–90s / 2–3×512 请求；acc 排 reload 前（或 reload 后 warm≥2–3min）；acc8×2 弃前 2 轮；记 decode_time/drafts/AL/tps；噪声 ±3–8% → 多轮中位/同窗对照。
- 精度/并发不退化即可保留（小臂不设 0.1ms 硬门槛）；负结果如实入档。
- 改源码/配置后清 `torch_compile_cache` 再重启；只 `docker restart` 不重建容器（DVA 在容器可写层）。
