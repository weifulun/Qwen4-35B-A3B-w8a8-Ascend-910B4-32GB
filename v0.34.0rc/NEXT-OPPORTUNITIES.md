# Qwen4-35B-A3B（W8A8）容量态 后续优化机会点（2026-12-20 更新）

> 当前终态（110）：DVA17/mode6（KV 5,639,008 / 5.38×@1M）+ vLLM 原生 KV offload（`--kv-offloading-size 256` → 32 GiB/rank，L1-only：只卸载 QSA-main L1 800 块）+ connector fastpath（A1/A2/A3）。
> 单流 code 234.9 tok/s（109）/ 227.9（110）；step 16.78–17.16 ms；AL 3.86–3.90；前缀内容容量 7,537,925 tokens（≈7.19×@1M，+33.7%）。
> 细节见 README.md §3.6–§3.9。

## 1. 本轮目标（Round-7）
- **C1 coding 250 tok/s**（当前 234.9/227.9）；**C4 / C8 并发吞吐**同时纳入目标（当前仅 512-tok chat 口径：c8 743 tok/s）。

## 2. 候选（按期望/可行性）
| # | 机会 | 预估/证据 | 风险/下一步 |
|---|---|---|---|
| 1 | **F3-v3：GDN 别名去重**（worker_kv 按 canonical unique pages 10,895,360 口径） | → 3153 chunks / 2,413,255 tokens / 有效 pinned 31.99 GiB/rank / 总 8,052,263（+42.8%） | 需 debug tensor offsets/layer_stride 确认 3 组同签名；容量增益，非直接 tok/s |
| 2 | **connector 残余开销**（fastpath 后仍有 ~1.5–2ms 可修？） | warm acc 17.25–17.45 ≈ base；probe decode-step 16.93；残余待测 | 计时桩定位；A2/A3 hardening（`_expedited_load_handler._transfers` / `_jobs` / `manager.has_pending_work`） |
| 3 | **reload 后 2–3 min 恢复期** | reload 后 warm 需 2–3min 回 17.85–18.05 | 找原因（cache/graph state）；以 acc 在 reload 前测规避门禁 |
| 4 | **prefix-retention**（长 prompt 重复请求保留 GPU prefix、免 CPU load 0.3s/2 chunks） | 2071tok×3：CPU load 184.287MB/req | 阈值/策略；108 mock 两场景（空闲不 store / 紧张 store） |
| 5 | 上游 vllm-ascend main P0/P1：`#26204`（union prefill metadata 跨层复用）、`#26964`（draft get_top_tokens）、`#26377`、`#26924`、`#24626`（CANN `union_sparse_gen`）、`#22538`（HC prefill rows≥512）、`#25143`（shared gate add） | 见 upstream review | 逐个评估/backport |
| 6 | `#25858` 零排序 top-k/top-p（条件候选；需解 A2+CANN9.3 UB overflow） | 仅非-greedy 采样有收益 | 条件立项 |
| 7 | DVA castonly headroom 0.055 / LIv2 root-cause+asset / HC_GEMV int8 长线 / GMM T1 专项 | round-4 遗留 | 专项 |
| 8 | 战略：升级 `v0.35.0rc` / upstream-port 分支 | 一次拿到 Qwen4Exp 系列 | 需重放 31+ 补丁 |

## 3. 已实测否证/回滚（勿重做）
- 速度态已下架（不再维护）。
- 外部 DRAM KV 池叠加 DVA17：block-size 断言不兼容；DVA-off + native offload（B）：acc +2.87ms、容量 −54% → 判负；DVA L2 复用为 offload 池：重写 DVA，不做。
- 小优化否证：DVA shrink_cast、GDN 融合包（C2a+prep+arm2）、target lm_head int8、MTP two-stage（neutral）、WO8-off、LIv2 自研、GMM T1、HC_GEMV NZ、mamba-align、DVA hoist 首版 no-op、TTFT T1/T2、上游 #25183/#26755、eager 尾 gate 剔除等（见 §3.6.4/§3.7.4/§3.8.4）。
- 平台否证：super/static kernel、fused_mc2=2、renderer8、grid8192、weight_nz_mode=2、HCCL NHR_V1、OMP_PROC_BIND、MTP K7、DFlash2 Phase-1、C21/C22、GEN 等。

## 4. 口径/纪律
- 性能：错峰/静默；bench r1 丢弃、r2–r12 中位；**acc/bench 必须 warmup**（health 后 60–90s；acc 排在 reload 前或 reload 后 warm≥2–3min；acc8×2 弃前 2 轮；`decode_time/drafts` 与 wall-step/AL/tps 交叉）；
- 判据：精度（GSM/needle 等）与并发不退化即可保留（小臂不设 0.1ms 硬门槛）；负结果如实入档；
- 任何源码/配置改动后清 `torch_compile_cache` 再重启；只 `docker restart` 不重建容器（DVA 在容器可写层）。
