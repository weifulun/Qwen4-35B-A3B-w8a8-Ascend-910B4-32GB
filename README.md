# 从干净 v0.32.0rc1 拉起 Qwen4-35B-A3B（W8A8）服务 —— 指导文档

> 目标读者：拿到一台 8×910B4 与干净镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1-pgo`，从零把本服务拉起的人。
> 本文所有命令、参数、数值均来自 8×910B4 真机生产实测（2026-12），非推测。
> `<NODE_IP>` / `<SSH_PASSWORD>` 等为占位符，请按本机实际情况替换。


## 性能数据（8× Ascend 910B4 32GB，TP8 + EP8，W8A8 + MTP spec3）

> 全部为真机实测。口径：`temperature=0`、thinking 关闭；长上下文场景用 `ignore_eos=true` 强制输出足额。
> 生产态 = `enable_super_kernel` + `enable_static_kernel` 均开启。

### 单流吞吐（512 token 输出，3 轮取均值）

| 负载 | 生产态 tok/s | 调优态 tok/s | 生产态增益 |
|---|---|---|---|
| essay（散文） | **85.9** | 79.2 | +8% |
| code（代码） | **120.3** | 108.9 | +10% |
| chat（对话） | **107.3** | 97.9 | +10% |

### 聚合吞吐（512 token 输出，`max-num-seqs=32`）

| 并发 | 生产态 tok/s | 每流 tok/s |
|---|---|---|
| c8 | ~550 | ~69 |
| c16 | ~930 | ~58 |
| c32 | ~1565 | ~49 |

### 长上下文场景（输入/输出 实测 token 数对齐）

**4K 输入 / 1K 输出**（prompt 4058 tok）

| 并发 | 生产态 tok/s | 调优态 tok/s | 生产态增益 |
|---|---|---|---|
| c1 | **91.5 ~ 96.7** | 87.7 | +4~10% |
| c2 | 156.3 | 150.5 | +4% |
| c4 | 291.7 | 262.0 | +11% |
| c8 | 491.4 | 452.1 | +9% |
| c16 | **753 ~ 815** | 741.3 | +2~10% |

**8K 输入 / 2K 输出**（prompt 8065 tok）

| 并发 | 生产态 tok/s | 调优态 tok/s | 生产态增益 |
|---|---|---|---|
| c1 | **97.5 ~ 97.8** | 89.5 | +9% |
| c2 | 169.9 | 152.6 | +11% |
| c4 | 300.2 | 276.1 | +9% |
| c8 | 511.6 | 460.9 | +11% |
| c16 | **831.8 ~ 841.7** | 739.7 | +13~14% |

> 区间来自多轮测量：c1 与 8K c16 复现性良好（±1–6%），**4K c16 波动可达 ±8%**，单轮不足以下结论。

### 精度（量化合格线）

| 数据集 | BF16 | W8A8 | 结论 |
|---|---|---|---|
| GSM8K 全量 1319 题 | 96.74% | **96.66%** | 与 BF16 等价 |
| GPQA-diamond 198 题（max_tokens 4096） | 64.65% | **67.17%** | 不降反升（噪声内） |

### 投机解码（MTP）

| 项 | 值 |
|---|---|
| 最优档位 | **spec3**（`num_speculative_tokens=3`，greedy） |
| 接受长度 | **2.2 ~ 2.5** |
| 逐位接受率 | 0.74 / 0.39 / 0.11（第 4 位仅 0.046 ⇒ spec4 −6.5%、spec7 −25~30%） |

### 资源占用

| 项 | 值 |
|---|---|
| 权重 | W8A8 ModelSlim 81.4 GB（20 分片，BF16 源 113.7 GB → 省 28%） |
| KV cache | ≈18 GiB/卡（`gpu-memory-utilization=0.88`） |
| PLE/Engram | 20.48B 参数表落 host（`engram cpu_offload=true`） |
| 首启耗时 | 调优态 6–8 分钟 / **生产态 35–55 分钟**（34 组静态内核编译） |

### 横向参考

同机同口径对比一个 dense 27B 模型（同为 TP8 / 8 卡）：

| 场景 | dense 27B | Qwen4-35B-A3B 生产态 | 比值 |
|---|---|---|---|
| 4K/1K c1 | 114.0 | 91.5~96.7 | 80% |
| 4K/1K c16 | 1029.7 | 753~815 | 79% |
| 8K/2K c1 | 147.5 | 97.5~97.8 | 66% |
| 8K/2K c16 | 1098.4 | 831.8~841.7 | 77% |

> 差距主要来自 MoE 每步固定开销（EP 集合通信约 5.7ms/step）与 prefill 效率（约 2.5× 慢）。
> 本机为 A2（910B4）硬件 profile，**不支持 MegaMoE 融合算子**（`CANN_MEGAMOE` 能力位不存在）；A3/A5 平台可再试 `enable_fused_mc2=2`。

---

## 仓库内容

| 路径 | 说明 |
|---|---|
| `README.md` | 本文（从干净镜像到验收的完整流程） |
| `configs/start.sh` | 服务启动脚本（热补丁重放 + jemalloc + vllm serve），占位符已脱敏 |
| `configs/run_container.sh` | `docker run` 模板（8 卡 + host net + shm 128g + cache 持久化） |
| `configs/model.env.example` | 节点变量样例（IP/NIC/端口/长度/seqs/util/block/EXTRA_ARGS） |
| `configs/qwen4_w8a8.yaml` | msmodelslim 量化配方（W8A8_DYNAMIC + 12 条 exclude） |
| `patches/apply_p1b_qsa_meta.py` | **最重要补丁**：QSA 元数据恢复上游 triton 单 kernel（单流 +8~12%） |
| `patches/apply_argmax_patch.py` | 给 MTP 补 `get_top_tokens`，解锁 local-argmax 归约 |
| `patches/sched_nct/` | 去掉 `_update_seq_lens_cpu` 的每步 D2H 停顿 |
| `patches/moe_tail_add/` | MoE 尾部 `_foreach_add` → `aclnnAdd`（逐位等价，~0.6ms/step） |
| `scripts/bench.py` / `bench_conc.py` / `eval_bench.py` | 单流 / 聚合 / 精度验收脚本 |

> 所有补丁均幂等、带 `.orig*` 备份、支持 `--revert`；`start.sh` 每次 boot 自动重放。

---

## §0 一页速查清单（照这个顺序做）

```
[ ] 1. 硬件/驱动/CANN 就绪：8×910B4 32GB；driver 25.5.1；容器自带 CANN 9.2.1
[ ] 2. 拿到 BF16 原始 checkpoint（Qwen4-35B-A3B，含 MTP 层）
[ ] 3. 改写 config.json 四个别名字段（否则架构不被识别，见 §2）
[ ] 4. 装 msmodelslim 26.1.0 + q4plugin adapter，按 §3 量化出 W8A8（~9 分钟）
[ ] 5. 产物自检：20 分片 / 93646 张量 / quant_model_description.json 93648 条
[ ] 6. 建部署目录（start.sh / model.env / run_container.sh / patches/ / lib/）
[ ] 7. docker run 起容器（8 卡 + host net + shm 128g，见 §5）
[ ] 8. 等 start.sh 跑完：调优态 6-8 分钟；生产态（static+super）35-55 分钟
[ ] 9. 验收：/health=200、/v1/models、单流 bench、GSM8K ≥94%
```

**两种启动模式，别搞混：**

| 模式 | additional-config | 首启耗时 | 用途 |
|---|---|---|---|
| **调优态** | `{"enable_cpu_binding":true,"enable_fused_mc2":1,"ascend_compilation_config":{"enable_npugraph_ex":true}}` | **6-8 分钟** | 做参数 A/B、改代码验证 |
| **生产态** | 上面 + `"enable_super_kernel":true,"enable_static_kernel":true` | **35-55 分钟**（34 组静态内核编译） | 最终交付 |

> **纪律：调优阶段一律用调优态**，否则每轮 A/B 都要等 40 分钟编译。

---

## §1 环境与镜像事实

| 项 | 值 |
|---|---|
| 硬件 | 8 × Ascend 910B4 32GB（硬件 profile = **A2**） |
| 宿主 CANN | 8.1.RC2 或 8.3.RC2（实测两种均可）；**容器内自带 CANN 9.2.1**，以容器内为准 |
| 宿主驱动 | 25.5.1，firmware 7.8.0.6.201 |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-pgo`（镜像 ID `3085b4d00c6a`） |
| 容器内 | vLLM 0.32.0 · vllm-ascend 0.32.0rc1(+pgo) · torch_npu 2.10.0.post7 · transformers 5.19.0 · CANN 9.2.1 |
| 宿主必须挂进容器 | `/usr/local/Ascend/driver`、`/usr/local/dcmi`、`/usr/local/bin/npu-smi` |

> **A2 能力位提醒**：`HardwareCapability.CANN_MEGAMOE == False`。所以 `enable_fused_mc2=2`（MegaMoE）在 A2 上会**静默回退**到 `dispatch_ffn_combine`，无收益（910C/A3-A5 才有此能力位）。

---

## §2 权重准备 A：BF16 checkpoint 与 **config 别名**（最关键的一步）

### 2.1 模型事实
Qwen4-35B-A3B：native multimodal MoE，**35B 总 / 3B 激活**，40 层，hidden 2048，256 专家选 8，1M 上下文，MTP 1 层。
原始 checkpoint 声明：
```json
"architectures": ["Qwen4MoeForConditionalGeneration"],
"model_type": "qwen4_moe"
```

### 2.2 为什么必须改写
- `transformers 5.19` 有 `Qwen4ExpConfig`，**没有 `Qwen4MoeConfig`**；
- vLLM / vllm-ascend 的模型注册表只认 `Qwen4Exp*`。

不改写 ⇒ 启动即报 `Model Architecture failed to be inspected` / 架构不被识别。

### 2.3 改法（四个字段，全部改）
把权重目录 `config.json` 改成：

```json
"architectures": ["Qwen4ExpForConditionalGeneration"],
"model_type": "qwen4_exp",
"text_config.model_type": "qwen4_exp_text",
"vision_config.model_type": "qwen4_exp"
```

- 保留 `language_model_only: false`（多模态侧仍可用）。
- **备份原文件**为 `config.json.orig`。
- 脚本：`scripts/patch_qwen4_config.py`（节点 上为 `/data/qwen4-deploy/patch_qwen4_config.py`）。**换任何新权重都要重跑这一步。**

> 已核实：Qwen3.8-Flash-Next 与 Qwen4-35B-A3B 的 **227/227 个 safetensors 张量名模式完全一致**，所以"用 Qwen4Exp 结构代码跑 Qwen4 权重"是安全的；别名改写后 transformers 能正确解析全部参数。

### 2.4 目录里应有什么（BF16 源）
`config.json`、`configuration.json`、`model-XXXXX-of-00033.safetensors`（33 分片，113.7GB）、`tokenizer*`、`chat_template.jinja`、`encoding_qwen4.py`、`processing_qwen4.py`、`preprocessor_config.json`、`generation_config.json`、`merges.txt`、`vocab.json`。

> 下载技巧：`modelscope download` CLI 只有 ~4.4MB/s；改用 **8 路并发 curl** 可达 46–258MB/s。
> 分片命名注意 `printf "model-%05d-of-00033.safetensors"`（曾因 `seq -w 1 33` 生成 2 位数字踩坑）。

---

## §3 权重准备 B：W8A8 量化（msmodelslim 26.1.0 + 自写 adapter）

> 量化在**容器内**做，不污染宿主。宿主与 pgo 镜像内都**没有** msmodelslim，需自行安装。

### 3.1 安装 msmodelslim
```bash
# wheel 来源：gitcode.com/Ascend/msmodelslim  releases tag_MindStudio_26.1.0.B100_002（58MB）
# 依赖 wheel 一并下载到 /data/qwen4-deploy/wheels/
docker exec -w /workspace/deploy q4quant bash -lc \
  "pip install --no-index --find-links=/workspace/deploy/wheels \
     msmodelslim-26.1.0-py3-none-any.whl <其余依赖 whl>"
docker exec q4quant bash -lc "msmodelslim --help"   # 期望: usage: msmodelslim [-h] {quant,analyze,tune} ...
```

### 3.2 注册 Qwen4 model adapter（**必需**）
msmodelslim 26.1.0 的 entry_points 注册表里**没有** qwen4/qwen4_exp，只有 `default` 与 qwen3_5_moe / qwen3_next 等。
```bash
bash /data/qwen4-deploy/install_q4plugin.sh
# 作用：把 q4_mslim_plugin 包 + dist-info 写进容器 site-packages，
#       并注册 entry_points [msmodelslim.model_adapter.plugins]:
#         Qwen4-35B-A3B                     = q4_mslim_plugin.qwen4_adapter:Qwen4ModelAdapter
#         Qwen4ExpForConditionalGeneration  = q4_mslim_plugin.qwen4_adapter:Qwen4ModelAdapter
# 自检：importlib.metadata 应能列出这两个名字
```
adapter（`q4plugin/qwen4_adapter.py`，15.8KB，派生自 `Qwen3_5ModelAdapter`）解决的四个差异：
1. 标定数据集只用纯文本（Qwen4 文本解码器 PTQ 不需要图像）；
2. `generate_model_forward` 用 Qwen4 文本解码器前向（含 PLE / hc_count / conv_mask），不用 Qwen3.5 的 VLM 融合前向；
3. `generate_decoder_layer` 只跑 40 个文本层；**MTP 层（`mtp.*`）保持 BF16，由后处理原样拷回**；
4. MoE 融合走自写 converter（Qwen4 router 使用 `config.norm_topk_prob`）。

### 3.3 量化配方（`qwen4_w8a8.yaml`）
```yaml
spec:
  runner: auto
  process:
    - type: linear_quant
      qconfig:
        act:    {scope: per_token,   dtype: int8, symmetric: true, method: minmax}
        weight: {scope: per_channel, dtype: int8, symmetric: true, method: minmax}
      include: ['*']
      exclude:
        - '*.ple.*'
        - '*attn_hyper_connection*'
        - '*mlp_hyper_connection*'
        - '*hyper_connection_mixer*'
        - '*shared_expert*'
        - '*shared_expert_gate*'
        - '*linear_attn*'
        - '*mlp.gate'
        - 'mtp*'
        - '*visual*'
        - 'lm_head'
        - '*embed_tokens*'
  save:
    - type: ascendv1_saver
      part_file_size: 4
  dataset: /workspace/deploy/qwen4_calib_cn48.jsonl   # data-free 路径下不实际参与计算
```
- `act per_token/int8 + weight per_channel/int8` = **W8A8_DYNAMIC**，vllm-ascend `--quantization ascend` 直接识别。
- **exclude 里的每一项都有理由**：GDN(`linear_attn`)、HC(`*hyper_connection*`)、shared expert、router(`mlp.gate`)、MTP、visual、lm_head、embed —— 量化它们会掉精度或破坏结构。

### 3.4 量化命令（原文）
```bash
docker exec -w /workspace/deploy q4quant bash -lc "msmodelslim quant \
  --model_type Qwen4-35B-A3B \
  --model_path /workspace/models/Qwen4-35B-A3B \
  --save_path  /workspace/models/Qwen4-35B-A3B-w8a8-mtp \
  --config_path /workspace/deploy/qwen4_w8a8.yaml \
  --device npu --trust_remote_code False"
```
**实测：9 分 02 秒**（40 层 × ~13s，NPU 逐层上卡，单卡峰值 HBM ~3.9GB）。日志末行应为 `===========SUCCESS===========`。

> **W8A8_DYNAMIC 是 data-free**：`LinearQuantProcessor.is_data_free()` 为真 ⇒ **没有标定前向**，per_channel minmax 权重是 scale 唯一来源。所以 48 条中文校准集实际不参与计算（留着只为将来换静态量化）。
> `--device cpu` 不可行：单层前向 6.8s，全量不可接受。

### 3.5 量化候选坑（会卡住 adapter）
- **PLE / Engram 是 43.2GB 单张量表**，checkpoint 按 128 个 `...ngram_embedding.shard_N.weight`（各 `[1250028,128]`）存放，与模型里单个 `nn.Embedding.weight` 不匹配；父类加载会漏掉它，且 `nn.Embedding.reset_parameters` 会对 2e10 元素做随机初始化（实测单线程 100% CPU、>5 分钟不结束）。
  → 处理：`patch(nn.Embedding.reset_parameters → no-op)` + `load_state_dict(strict=False)` + 标定阶段用零 stub 替换 `ple` 子层。**PLE 权重不量化、原样 BF16 拷回，对精度无影响。**

### 3.6 产物自检（必做）
| 检查项 | 期望 |
|---|---|
| `quant_model_description.json` | **93648 条** = 92310 `W8A8_DYNAMIC` + 1336 `FLOAT`（+group_size/metadata） |
| 分片 | `quant_model_weights-00001..00020-of-00020.safetensors`，共 **20 个** |
| 张量数 | **93646**，无重复键（`index.json` 按真实分片重建） |
| 体积 | **81.4 GB**（BF16 113.7GB → 省 28%；专家 int8、其余 BF16） |
| 命名 | 专家展开为 `model.language_model.layers.N.mlp.experts.{i}.{gate,up,down}_proj.weight(+_scale/_offset)` |
| 排除项 | `linear_attn`/HC/shared_expert/`mlp.gate`/`ple.*`/`mtp.*`/`visual.*`/`embed_tokens`/`lm_head` 均为 **FLOAT** |
| 融合专家 | 产物中 **0 个** `mlp.experts.gate_up_proj|down_proj`（已被 per-expert 取代，属预期） |
| config 别名 | 四个字段齐全（见 §2.3） |

**收尾两个脚本**（务必跑，否则产物不完整）：
- `merge_missing.py`：把 40 层之外的 **PLE 分片表 / MTP / embed / lm_head** 从 BF16 原样拷回并标 FLOAT；
- `normalize_parts.py`：分片命名归一 + `index.json` 重建。

> 踩坑：第一版 merge 脚本把**融合专家（64GB）**误当缺失张量拷回，产物变 136GB。修正后全量校验 = 0 重复键、仅 80 个融合 key 缺席。

### 3.7 精度基线（验收锚点）
| 数据集 | BF16 | W8A8 |
|---|---|---|
| GSM8K 全量 1319 | 96.74%（1276） | **96.66%（1275）** |
| GPQA-diamond 198 | 64.65% | 67.17%（max_tokens 4096；2048 会截断 89/198） |

⇒ **W8A8 与 BF16 精度等价**，是这条量化配方的合格线。

---

## §4 部署目录与补丁

### 4.1 目录结构
```
/data/qwen4-deploy/            # 部署节点（另一台机器上目录名为 /data/qwen4-deploy）
├── start.sh                        # 服务启动脚本（含热补丁重放 + jemalloc + vllm serve）
├── model.env                       # 节点相关变量（IP/NIC/端口/长度/seqs/util/block/EXTRA_ARGS）
├── run_container.sh                # docker run（8 卡 + 挂载 + entrypoint=start.sh）
├── patches/
│   ├── sched_nct/apply_sched_nct.py           --apply/--rollback
│   ├── moe_tail_add/apply_moe_tail_add.py     --apply
│   ├── apply_argmax_patch.py                  # 给 AscendQwen4ExpMTP 补 get_top_tokens
│   └── apply_p1b_qsa_meta.py                  # ★ 最重要，见下
├── lib/libjemalloc.so.2            # 432KB
├── bench.py / bench_conc.py / eval_bench.py / sustained_load.py   # 验收工具
└── cache/                          # 挂成容器 /root/.cache（torch_compile_cache 落这里）
```

### 4.2 四个补丁的作用（`start.sh` 每次 boot 幂等重放）

| 补丁 | 作用 | 收益 |
|---|---|---|
| `sched_nct` | 去掉 `_update_seq_lens_cpu` 的每步 D2H 停顿 | 沿用 Flash-Next 实测 |
| `moe_tail_add` | MoE 尾部 `_foreach_add`(18.65µs) → `aclnnAdd`(3.96µs)，逐位等价 | ~0.6ms/step |
| `apply_argmax_patch.py` | 解锁 MTP 的 local-argmax 归约 | 中性（保留无害） |
| **`apply_p1b_qsa_meta.py`** | **QSA 侧缓存元数据恢复上游 triton 单 kernel**（把 `tl.extra.cuda.gdc_launch_dependents()` 换成 `pass`，并把 `build_qsa_metadata` 指向 triton 版） | **单流 +8~12%、c8 +4% —— 全清单最重要的一项** |

> 每个补丁都幂等、带 `.orig*` 备份、支持 `--revert`。**写补丁时必须保持这三条**，否则容器重建就丢。
> `apply_p1b` 的一个历史坑：第一版把 PDL 调用替换成注释，留下空 `if launch_pdl:` 体 ⇒ `SyntaxError` ⇒ 注册表报 `Model Architecture failed to be inspected`。正确做法是原地放 `pass` 并保持缩进，同时 `ast.parse` 自检。

---

## §5 容器启动

### 5.1 `run_container.sh`（照抄即可）
```bash
#!/usr/bin/env bash
set -euo pipefail
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.32.0rc1-pgo}"
NAME="${NAME:-qwen4-35b-a3b-w8a8}"
docker rm -f "$NAME" 2>/dev/null || true
DEVICES=(); for i in 0 1 2 3 4 5 6 7; do DEVICES+=(--device "/dev/davinci$i"); done
docker run -d --name "$NAME" \
  --privileged --net=host --ipc=shareable --shm-size=128g \
  "${DEVICES[@]}" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v /data/qwen4-deploy/cache:/root/.cache \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /data/models/Qwen4-35B-A3B-w8a8-mtp:/workspace/Qwen4-35B-A3B-w8a8-mtp \
  -v /data/qwen4-deploy:/workspace/deploy \
  --entrypoint bash "$IMAGE" /workspace/deploy/start.sh
```

要点：
- **`--ipc=shareable --shm-size=128g`**：8 个 worker 的 SHM 广播需要大 shm，给小了会直接起不来。
- `--net=host` + `HCCL_IF_IP/local IP`：HCCL 需要知道走哪块网卡。
- `cache` 挂载到 `/root/.cache`：`torch_compile_cache` 与静态内核产物落这里，**复用编译产物能省大量时间**。
- 日常重启用 `docker restart`（保留 FS 与已应用的补丁）；**不要**用 `run_container.sh` 做日常重启（它会 `rm -f` 重建并触发重编译）。

### 5.2 `model.env`（节点相关，逐机改）
```bash
MODEL_PATH=/workspace/Qwen4-35B-A3B-w8a8-mtp
LOCAL_IP=192.0.2.10            # 本机 IP（HCCL_IF_IP）——填本机实际内网地址
NIC_NAME=eth0                  # 填本机与 HCCL 对应的网卡名
PORT=8080
SERVED_NAME=qwen4-35b-a3b-w8a8
MAX_MODEL_LEN=32768
MAX_NUM_SEQS=32
GPU_MEM_UTIL=0.88
BLOCK_SIZE=768
MAX_NUM_BATCHED_TOKENS=4096
EXTRA_ARGS='--speculative-config {"method":"mtp","num_speculative_tokens":3,"enforce_eager":false,"draft_sample_method":"greedy","use_local_argmax_reduction":true}'
```

---

## §6 `start.sh` 逐项解释（可直接照抄）

### 6.1 环境变量（顺序与值都有讲究）
```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=1        # 必需：Qwen4 的 engram cpu_offload 只在 V2 runner 可用
export VLLM_ENGINE_READY_TIMEOUT_S=7200  # 静态内核编译要 35-55 分钟，超时给小了会被杀
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME" HCCL_SOCKET_IFNAME="$NIC_NAME"
export HCCL_BUFFSIZE=4096 HCCL_CONNECT_TIMEOUT=1200
export HCCL_OP_EXPANSION_MODE=AIV        # ★ AIV：集合通信用 AI Vector 核，Flash-Next 战役实测收益大
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1
export VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT=300
```
（可选）`LD_PRELOAD=/workspace/deploy/lib/libjemalloc.so.2` + `FN_JEMALLOC=1`：小幅正收益。

### 6.2 vLLM 启动参数（生产值）
```bash
exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
  --max-model-len 32768 --max-num-seqs 32 \
  --max-num-batched-tokens 4096 --gpu-memory-utilization 0.88 \
  --block-size 768 \
  --enable-prefix-caching --mamba-cache-mode align --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":1,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_super_kernel":true,"enable_static_kernel":true}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false,"draft_sample_method":"greedy","use_local_argmax_reduction":true}'
```

关键参数的由来（都做过 A/B）：

| 参数 | 值 | 为什么是这个值 |
|---|---|---|
| `--tensor-parallel-size 8 --enable-expert-parallel` | TP8 + EP8 | 单机 8 卡；EP 比 TP-MoE 快 3.3~6.9%（关 EP 实测更慢） |
| `--max-num-seqs` | **32** | 必须 ≥ 且为 TP 的倍数；16→32 让 c32 从 640 → 1365 |
| `--max-num-batched-tokens` | **4096** | 8192→4096 小幅正（跨两节点同向） |
| `--gpu-memory-utilization` | 0.88 | KV ≈ 18 GiB/卡 |
| `--block-size` | **768** | 约束：128 的倍数且能被 compress_ratio(4) 整除；512/768 实测中性 |
| `--mamba-cache-mode align` | on | Qwen4 是 GDN/QSA 混合注意力，必须 align |
| `--async-scheduling` | on | 让 engine 提前一步 |
| `--engram-config cpu_offload:true` | on | PLE 20.48B 表落 host；搬上 HBM 无收益 |
| `--speculative-config` | **spec3 greedy + local-argmax** | 逐位接受率 0.74/0.39/0.11、第 4 位仅 0.046 ⇒ **spec3 最优**；spec4 −6.5%、spec7 −25~30% |
| `enable_fused_mc2: 1` | 1 | **注意它是 0/1/2 三态**：1 = `dispatch_ffn_combine`（正解）；**2 = MegaMoE，A2 上静默回退无收益**；0 = 关闭，更慢 |
| `enable_super_kernel` + `enable_static_kernel` | 生产态成对开 | **只开 super 会报错**（`Super kernel generation requires static kernel to be enabled`） |

---

## §7 验收（缺一不可）

```bash
# 1. 存活
curl -s localhost:8088/health                    # 期望 200
curl -s localhost:8088/v1/models | python3 -m json.tool | head   # 期望 max_model_len 正确

# 2. 单流吞吐（先 warmup 一轮，丢掉首个 essay——首请求有 JIT 污染）
python3 /workspace/deploy/bench.py http://127.0.0.1:8088 qwen4-35b-a3b-w8a8 warm
python3 /workspace/deploy/bench.py http://127.0.0.1:8088 qwen4-35b-a3b-w8a8 R1
python3 /workspace/deploy/bench.py http://127.0.0.1:8088 qwen4-35b-a3b-w8a8 R2

# 3. 聚合
python3 /workspace/deploy/bench_conc.py http://127.0.0.1:8088 qwen4-35b-a3b-w8a8 T "8,16,32" 512

# 4. 精度（最重要，量化是否合格就看这个）
python3 /workspace/deploy/eval_bench.py --base http://127.0.0.1:8088 \
  --model qwen4-35b-a3b-w8a8 --suite gsm8k --limit 200 --thinking 1 --max-tokens 2048
```

### 生产参考值（交付态实测）
| 指标 | 值 |
|---|---|
| 单流 essay / code / chat | 79 / 120 / **107** tok/s |
| 聚合 c8 / c16 / c32 | ~550 / ~930 / ~1565 tok/s |
| GSM8K 200 题 | **94~96%**（全量 1319 = 96.66%） |
| spec 接受长度 | 2.2~2.5 |

### 4K/8K 长上下文对拍参考（Qwen4 生产态 vs 同规模 dense 27B 参考，同 TP8/8 卡）
| 场景 | 并发 | 27B 参考 | Qwen4@节点 |
|---|---|---|---|
| 4K in / 1K out | c1 | 114.0 | 91.5~96.7 |
| 4K in / 1K out | c16 | 1029.7 | 753~815 |
| 8K in / 2K out | c1 | 147.5 | 97.5~97.8 |
| 8K in / 2K out | c16 | 1098.4 | 832~842 |

---

## §8 调优态 ↔ 生产态切换

```bash
# 切生产态：把 additional-config 的 ascend_compilation_config 改成
#   {"enable_npugraph_ex":true,"enable_super_kernel":true,"enable_static_kernel":true}
# 注意两个 flag 必须在 ascend_compilation_config **内部**，放到顶层会报
#   pydantic: enable_super_kernel Unexpected keyword argument
docker restart qwen4-35b-a3b-w8a8      # 首次 35-55 分钟（34 组静态内核编译）
```
- 编译进度看日志：`static kernel compile success` 计数到 **34**。
- **实测收益（节点，同口径）**：单流 +4~10%、**高并发 c8/c16 +9~14%**；8K 场景更稳定。
- 编译产物落在容器 `/workspace/static_kernel_compile_outputs`；若把 `cache` 目录持久化挂载，**同容器 FS 内重启可复用，二次启动 graph capturing 从 2075s 降到 254s**。
- **不要**为了一次性 A/B 去开生产态（每轮多等 40 分钟）。

---

## §9 已知坑与排错（按踩坑频率排序）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | `Model Architecture failed to be inspected` | config 别名未改（§2），或补丁语法错误 | 改 config 四个字段；`python3 -c "import ast;ast.parse(open(p).read())"` 自检补丁 |
| 2 | `cudagraph_capture_sizes [1,2,4] does not contain values that are multiples of tp_size 8` | `max_num_seqs` 不是 TP 的倍数 | `max-num-seqs` 设 16/32（8 的倍数） |
| 3 | `Super kernel generation requires static kernel to be enabled` | 只开了 super | 两个 flag **成对**开，且都在 `ascend_compilation_config` 内 |
| 4 | `pydantic ValidationError: enable_super_kernel Unexpected keyword argument` | 把 flag 放到了 additional-config 顶层 | 放进 `ascend_compilation_config` |
| 5 | `ValueError: too many values to unpack (expected 10)`（崩在 graph 捕获 / `npu_fx_compiler.py`） | **改了被 trace 的代码后 `torch_compile_cache` 复用了不匹配 artifact** | 重启前 `mv cache/vllm/torch_compile_cache ...stale_HHMM`，再重建容器（全量重编 ~10min） |
| 6 | `NPU out of memory. Tried to allocate ... GiB`（KV 分配期） | `max-model-len` 过大（如 1M）+ KV 池 + 额外 draft KV | 降 `MAX_MODEL_LEN`（32768 够用），或降 `MAX_NUM_SEQS` |
| 7 | 首次启动 `torch.OutOfMemoryError` 但显存看起来没满 | `PYTORCH_NPU_ALLOC_CONF` 未设 | `expandable_segments:True` |
| 8 | 服务起来但 health 一直 000，日志停在编译 | 静态内核在编译（正常） | 等；`VLLM_ENGINE_READY_TIMEOUT_S` 必须 ≥7200 |
| 9 | 单流数字忽高忽低（如 54.9 vs 65.3） | ACL graph 按 batch size 抓取，**预热未走完** | 固定纪律：**起服 → warmup×2 → 测 2 轮取第二轮** |
| 10 | 压测时数字异常低 | 与压测并发跑 `npu-smi info` | **永远不要边压测边采样**（c32 会掉 43%） |
| 11 | `index_share_for_mtp_iteration` 设了没效果 | 它在 `--speculative-config` 里被静默忽略 | 放 `--hf-overrides`（但实测中性，不必设） |
| 12 | `use_local_argmax_reduction` 报 `AscendQwen4ExpMTP does not implement get_top_tokens()` | 缺方法 | `apply_argmax_patch.py` 补上 |
| 13 | `enable_adaptive_verification` 起不来 | 与 local-argmax 互斥；且 `AscendGDNFusedAttentionBackend` 不支持 device 侧裁剪验证 | **该 backend 不支持，放弃此路** |
| 14 | SSH 到本机反复失败 `rc=5` | 口令里的 `#` 被 bash 当注释；连续失败会触发 fail2ban 封 IP | 用 `export SSHPASS='...'` + `sshpass -e`；**每次只试一次，绝不换密码重试** |
| 15 | 从被封的 IP 连不上，换机器也连不上 | fail2ban 按源 IP 拉黑 | 换一台未被封的机器作跳板（如 节点） |
| 16 | `npu_grouped_matmul` 单测报 `GroupedMatmulKernelNpuOpApi.cpp:349` | 生产走 fused_moe 内部路径，单独调用形态不同 | 不要单独调，走服务路径测 |
| 17 | 改 `--speculative-config` 后 draft 行为没变 | 存在两套验证路径 | 本镜像上 GPU runner 有 `EagleProposer`/`DFlashProposer`；**Qwen4Exp 架构另有白名单**（只放行 mtp/ngram） |

---

## §10 日常运维与回滚

```bash
# 快速重启（保留补丁与编译产物）
docker restart qwen4-35b-a3b-w8a8

# 改了被 trace 的代码 → 先清缓存再重启
mv /data/qwen4-deploy/cache/vllm/torch_compile_cache \
   /data/qwen4-deploy/cache/vllm/torch_compile_cache.stale_$(date +%H%M)

# 回滚单个补丁
docker exec qwen4-35b-a3b-w8a8 python3 /workspace/deploy/patches/apply_p1b_qsa_meta.py --revert

# 停服务
docker stop qwen4-35b-a3b-w8a8

```

### 观测口径（这套栈上唯一可信的三种）
1. **端到端吞吐**：SSE chunk 到达时间戳（spec decode 每步把该步接受的 token 一次性吐出 ⇒ chunk 间隔 = step 时间、token/chunk = 接受长度）。
2. **device 时间**：**NPUGraph 捕获 + replay 斜率**（抓 1 次 t1、抓 10 次 t10，`per_call=(t10−t1)/9`）。**eager 计时不可用**——triton-ascend 单次 launch 的 host 成本就有 150–200µs，淹没 kernel 本身。
3. **函数级 host 归因**：官方解析器（**不要自建二进制解析器**）：
```python
from torch_npu.profiler.analysis.prof_parse._fwk_file_parser import FwkFileParser
ev = FwkFileParser("<rank_dir>").get_python_trace_data({})
# dict: name/ts/dur/args(Python id, Python parent id) → 用 id/parent id 算独占时间
```
**口径合并**：总量测量用 `synchronize()` 前置；**但阶段拆分只能靠函数级独占时间**（sync 前置会把"等待前序 device 工作"算进当前函数）。
**采样前必须有持续负载**：512-token 的轮次 0.5 秒就打完了，短 bench 采样会全空转。

---

## §11 附录

### 11.1 关键路径
| 内容 | 路径 |
|---|---|
| W8A8 权重 | `/data/models/Qwen4-35B-A3B-w8a8-mtp`（76G，20 分片） |
| BF16 源权重 | `/data/models/Qwen4-35B-A3B`（113.7G，33 分片） |
| 部署目录 | `/data/qwen4-deploy`/ `/data/qwen4-deploy` |
| 量化 wheel | `/data/qwen4-deploy/wheels/msmodelslim-26.1.0-py3-none-any.whl` |
| 量化配方 | `/data/qwen4-deploy/qwen4_w8a8.yaml` |
| adapter | `/data/qwen4-deploy/q4plugin/qwen4_adapter.py` + `install_q4plugin.sh` |
| 主报告 | `/data/qwen4-deploy/optimization-report.md`（~1000 行，全部 A/B 与判否留证） |

### 11.2 关键 file:line 索引（改代码时需要）
| 内容 | 位置（容器内） |
|---|---|
| Qwen4 模型实现（NPU 实际加载的是 **amd/** 版，`is_rocm()` 为真） | `vllm/vllm/models/qwen4_exp/amd/model.py` |
| MTP 层 | `vllm/vllm/models/qwen4_exp/amd/mtp.py` |
| QSA 元数据（P1b 改这里） | `vllm/vllm/models/qwen4_exp/common/qsa_cache.py` |
| HC triton kernels | `vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/hc.py` |
| GDN 元数据 builder | `vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py` |
| 架构白名单（spec method） | `vllm/vllm/model_executor/models/config.py:951` |
| mc2 三态语义 | `vllm-ascend/vllm_ascend/ascend_config.py:673-680` |
| AscendCompilationConfig 默认值 | `vllm-ascend/vllm_ascend/ascend_config.py:117-127` |
| 静态内核编译 | `torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/static_kernel.py` |

### 11.3 一句话总结
> **架构别名（§2）+ W8A8 配方（§3）+ 四个热补丁（§4，尤其 P1b）** 是本服务能在干净 v0.32.0rc1 上跑起来的三个前提；
> **`max_num_seqs` 为 TP 倍数、super/static 成对开且放进 `ascend_compilation_config`、改代码后清 `torch_compile_cache`** 是三个最容易翻车的地方。
