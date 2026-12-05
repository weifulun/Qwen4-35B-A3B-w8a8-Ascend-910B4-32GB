# A/B 交接卡 — `seq_lens` 去掉 D2H 阻塞（用 scheduler 的 host 值；gated，默认 OFF）

## 为什么（py-spy 实测）
`_update_seq_lens_cpu` 里的 `num_computed_tokens_event.synchronize()` 占主线程 decode host 时间 **24.4%**，
每 step 阻塞一次、且阻塞本身是"等上一步 device 排空" ⇒ host 只有 ~1 step 前瞻 ⇒ device 出现 17–18ms 空闲。

## 关键发现：**同一份数值 scheduler 已经送到 host 了**
`vllm/v1/core/sched/output.py:151`：
```python
class CachedRequestData:
    req_ids: list[str]
    num_computed_tokens: list[int]   # ← 与 req_ids 平行，纯 Python int，随 SchedulerOutput 下发
```
它是**决定本步调度的权威值**（由上一步的接受结果算出），与 device 上 `post_update` 写入的值一致。
⇒ 用它可以**完全去掉这次 D2H + 阻塞**，且**数值不变**。

## 改了哪一行
`vllm_ascend/worker/v2/model_runner.py`（`_update_seq_lens_cpu`）：
```python
- self.num_computed_tokens_event.synchronize()
- for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
-     req_index = ...; self.req_states.num_computed_tokens_cpu[req_index] = self.num_computed_tokens_cpu[req_index]
+ _snct_fill(self, scheduler_output)   # --- SNCT ---
```
`_snct_fill`（文件尾）：flag 开且 `scheduled_cached_reqs.num_computed_tokens` 可用 ⇒ 用 host 值；
否则**走原路径**（完全不变）。flag 在 **import 时一次性解析** ⇒ traced forward 零 flag 读取（KF-1）。

## 安全网（`--shadow`，默认内置）
D2H 仍照常发起，但**不再阻塞**；每次用 `event.query()`（非阻塞）看它是否已完成，
完成时对比 host 值与 device 值，不一致就 `print("[snct] WARN mismatch ...")` 并累计计数。
⇒ 若"调度器值"与"device 值"有任何漂移，会在日志里立刻暴露，不会静默算错。

## 安装 / 开关 / 回滚
```bash
python3 /workspace/deploy/sched_nct/apply_sched_nct.py --apply     # 只写源码，默认 OFF
printf '{"sched_nct": true}\n' > /data/qwen38-flash-deploy/snct_flags.json
python3 /workspace/deploy/sched_nct/apply_sched_nct.py --revert    # 逐字节复原（沙盒已验证）
```

## 判据（四条）
1. **数值**：`probe sha` 不变 + 同 prompt 100 token 输出逐位一致；
2. **阻塞消失**：py-spy 采样里 `Event.synchronize` 占比 **24.4% → 明显下降**（或 api_statistic 的 `aclrtSynchronizeEvent` 次数下降）；
3. **性能**：`ms/step` 下降（预期 **2–6ms**，取决于原来 24.4% 里有多少是纯等待）；`device_util.py` 利用率↑；
4. **日志**：**不能出现** `[snct] WARN mismatch`（出现即证明"调度器值≠device 值"，必须回滚）。

## 风险
| 风险 | 兜底 |
|---|---|
| 调度器值与 device 值在 mamba align 后会不同 | shadow 检查逐 step 对比并告警；有 WARN 就回滚 |
| `num_computed_tokens` 只覆盖 `scheduled_cached_reqs`（新 prefill 不在内） | 与原实现同一子集（原代码也只覆盖它） |
| 其它路径（PP/DCP/PCP）依赖精确 host 计数 | flag 默认 OFF；`sync_spec_pp_cpu_counts` 为真时仍走原路径 |


---

## 实测结果（2026-11-29，optimizer）
**单点收益 ≈ 3.5 ms/step**（Lead 汇总口径；host 阻塞 24.4% 里真正变成关键路径的那部分）。
→ 结论：**"切掉每 step 的 host 阻塞"比"磨 launch 个数"回报高一个量级**（后者 hc 三件套 321 launch 换 0ms）。
证据链：源码 gated ✓ / flag true ✓ / **PID1 environ 有 `FUSE_EXT_SO`（KF-8 第 3 条）** ✓ / 无 `[snct] WARN mismatch` ✓。
