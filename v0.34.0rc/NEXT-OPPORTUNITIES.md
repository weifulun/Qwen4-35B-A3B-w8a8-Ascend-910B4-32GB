# Qwen4-35B-A3B（W8A8）后续优化机会点（终态 v7 后）

> 终态 v7（Round-13 八项 KEEP）：c1 **15.0–15.1 ms**（decode step）、c4 21.0–22.0、c8 25.7–26.3、
> c16 1407–1623（gate 1478–1519，ok32）；AL 3.85–3.95；
> 容量：KV 5,639,008 / 7,502 blocks + CPU tier 4,730 / 3,620,266 → 总 9,259,274（8.83×@1M）。

## 1. 缺口（当前未达）
- **C1 250 tok/s**：decode 15.0–15.1 ms，需 ≤14.5 ms（−0.5–0.6 ms）；实测最高 ~247–251（有波动）。
- **c4 / c8**：c4 21.0–22.0（目标 676 tok/s）、c8 25.7–26.3（目标 1125 tok/s）。
- c16 已过 gate（≥1400，ok32）。

## 2. 候选（按性价比）

### 2.1 host / 采样路径（当前主攻）
- host 归因（c1 稳态）：`sample_tokens` ≈5.5–6.5 ms/step ≈ phase exec 10.8 + sample 5.8 ≈ 16.6 ≈ wall 19.4 的 86% → host 接近关键路径；
- `compute_logits` 0.75–0.98 ms（其中 lm_head vocab TP all-gather 0.39–0.52 ms 最大单项）；
- Rejection verify 1.25–1.50 ms（6 launch + ~12 new_empty）；`spec.propose` 1.9–2.3 ms（ACL replay host launch 固有）；
- GDN recurrent 重写、lm_head dispatch 融合、Rejection verify 减 launch、#27093 子项（pack/GBSA prep/HC combine）、
  短折叠 device 动态重设计、pair multi-req、retention v2b 等。

### 2.2 长线（device）
- **MoE 行税**（c8 6.72 ms/step，GMM2/GMM1 后续）；**GDN recurrent**（超出 protoB 的 AscendC 重写）；
  **HC GEMV bs≥4 走 MatMulV2**（M-tile≥32）；#27093 余子项；KV fp8（GBSA dtype 阻塞，需 CANN）；
  DFlash2（已否证，需重评）；static kernel（已否证）；v0.35 升级。

### 2.3 TTFT（R15 专项 0 KEEP 后剩余）
- 固定 ~0.145 s 小档平台**尚未干净分解**（短 prompt 的 TTFT 占比最大；可能的大头：host / `qsa_prepare`×10 / sample / 首 token）；
- HC 融合 **H1b/H5**（gm→up epilogue / cn+down，省 ~0.98 GB/boundary）：上限 −150–300 ms@长 ctx，
  需自写 MIX/catlass GEMM epilogue（3–5 d+、高风险）；
- MoE prefill：M5（gating+topk+Slice+routing 融合）−0.2–0.5 s@131K；M9（routing 零写裁剪）−0.02–0.05 s；
- GDN prefill：P3①（`npu_chunk_gated_delta_rule` 融合，−1–4 ms/42 tok）、P2 chunk metadata cache、P4 conv/gating；
- QSA：T1（#27093 normrope prefill 解锁，−2 ms 级）、T4（compress persistent / pack 2D / GBSA prep 2D，−0.2–1.5 ms）；
- 结构性：prefix caching / prefix-retention（多轮场景 −0.1–0.4 s）、P/D 分离（prefill 节点专门化）。

## 3. 已关闭 / 否证（勿重复）
- R15 TTFT：C1（关 prefill 捕获）、C1b/C1c（cap1024 + MC2 解耦）、H-prep-item-hoist、DVA req-hoist、
  host-sync 诊断、**HC prefill A 包（H3u+H1a+H2a）** —— 全部否证 / 归档（见 README §7；慢态根因 = stale torch_compile_cache）。
- R13/R12/R11：A4-merge、QuantLI V2、CJ-3、CJ-5、短折叠 device 动态、batch-sharded sampling、pack、AL K4/K6、
  G-cheap、MegaMoe、HC R14 int8、AIV cn2、外部 KV 池 + DVA17、DFlash2、static/super kernel、KV fp8 等。
- 完整清单见 README §6。

## 4. 口径 / 纪律
- **C1 主判** = code-only×8 中位（warm，≥8 轮，code prompt 单流 512 tok）；**C4/C8** = 512 tok burst warm；
  同窗 warm base 对账；A-B-A 反漂移；
- **门禁**：C1 不劣化 + c4/c8/c16 不退化（C16 ±1–2%、ok32、AL≥0.95×）+ GSM50/100 + needle 131K 必过 +
  safety + verify + KV；负 → revert → gate ALL_OK；
- **TTFT 协议**（README §7）：clean env + 清 `torch_compile_cache` + restart + settle/warmup + 全档 salt +
  `cached_delta=0` + rounds ≥5 + A-B-A；`profiler-config` 会扰动 TTFT，trace 窗独立；
- **测量纪律**：GEMV tiling 一律冷测；profile 态 wall/host/comm 膨胀 ~3× → 用非 profile step 交叉；
  multi-rank export 才可信；日志静默（`apply_q4_quiet_logs.py`）；
- **教训**：verify 只核文件 sha 不足 → 需 arm-trace / runtime counter 验路径命中；op micro ≠ E2E
  （按 service trace 份额与边界折算）。
