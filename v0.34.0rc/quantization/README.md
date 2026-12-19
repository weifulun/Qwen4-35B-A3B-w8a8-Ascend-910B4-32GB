# Qwen4-35B-A3B 的 W8A8 量化配方（msmodelslim 26.1.0 + 自写 adapter）

> 本目录是 `Qwen4-35B-A3B-w8a8-mtp` 权重的**量化配方与算子**（BF16 → W8A8，ModelSlim **AscendV1 / W8A8_DYNAMIC**）。
> 与本仓库的 v0.34.0rc1 速度态 / 容量态服务配合使用（`--quantization ascend`）。
> 实测：量化 **9 分 02 秒**（单卡 NPU 逐层上卡，峰值 HBM ~3.9 GB）；GSM8K 全量 1319 题 BF16 96.74% vs W8A8 **96.66%**（等价）。

## 文件
| 文件 | 说明 |
|---|---|
| `qwen4_w8a8.yaml` | **量化配方**（msmodelslim_v1）：`linear_quant`（act per_token int8 minmax + weight per_channel int8 minmax = W8A8_DYNAMIC），`exclude` 12 条，`ascendv1_saver`（part_file_size 4） |
| `qwen4_adapter.py` | msmodelslim 的 Qwen4 model adapter（15.8 KB，派生自 `Qwen3_5ModelAdapter`；注册 `Qwen4-35B-A3B` / `Qwen4ExpForConditionalGeneration`） |
| `install_q4plugin.sh` | 在量化容器内安装 `q4_mslim_plugin` + entry_points 注册 |
| `make_calib.py` | 生成中文校准集（W8A8_DYNAMIC 是 data-free，校准集不参与计算，仅留作未来静态量化） |
| `qwen4_calib_cn48.jsonl` | 48 条中文校准集（配方 `dataset:` 指向它） |
| `merge_missing.py` | **收尾脚本 1**：把 40 层之外的 PLE 分片表 / MTP / embed / lm_head 从 BF16 原样拷回并标 FLOAT |
| `normalize_parts.py` | **收尾脚本 2**：分片命名归一（`quant_model_weights-00001..00020-of-00020.safetensors`）+ `index.json` 重建 |
| `patch_qwen4_config.py` | 处理 config 别名（4 个字段） |

## 配方要点（`qwen4_w8a8.yaml`）
- `act: {scope: per_token, dtype: int8, symmetric: true, method: minmax}`
  `weight: {scope: per_channel, dtype: int8, symmetric: true, method: minmax}` → **W8A8_DYNAMIC**（vllm-ascend `--quantization ascend` 直接识别）。
- **exclude 每一项都有理由**（这些层保持 BF16）：
  - `linear_attn*` = GDN 投影（量化会掉精度）
  - `*attn_hyper_connection*` / `*mlp_hyper_connection*` / `*hyper_connection_mixer*` = HC
  - `*shared_expert*` / `*shared_expert_gate*` = shared expert
  - `*mlp.gate` = router
  - `mtp*` = MTP 投机头
  - `*visual*` / `lm_head` / `*embed_tokens*`
  - `*.ple.*` = PLE/Engram（43.2 GB 单张量表，见下）
- `save: ascendv1_saver, part_file_size: 4`。
- `dataset:` data-free 路径下不实际参与计算。

## 步骤
> 量化在**容器内**做；宿主与 pgo 镜像内**没有** msmodelslim，需自行安装（下文容器名 `q4quant` 为示例）。

### 1. 安装 msmodelslim 26.1.0
```bash
# wheel 来源：gitcode.com/Ascend/msmodelslim  releases tag_MindStudio_26.1.0.B100_002（约 58MB）
# 依赖 wheel 一并下载到 /workspace/deploy/wheels/
docker exec -w /workspace/deploy q4quant bash -lc \
  "pip install --no-index --find-links=/workspace/deploy/wheels \
     msmodelslim-26.1.0-py3-none-any.whl <其余依赖 whl>"
docker exec q4quant bash -lc "msmodelslim --help"
```

### 2. 注册 Qwen4 model adapter（必需）
msmodelslim 26.1.0 的 entry_points 里**没有** qwen4/qwen4_exp（只有 default / qwen3_5_moe / qwen3_next 等）：
```bash
bash /workspace/deploy/install_q4plugin.sh     # 需先把 q4plugin/qwen4_adapter.py 放到 /workspace/deploy/q4plugin/
# 自检：importlib.metadata 应能列出 Qwen4-35B-A3B / Qwen4ExpForConditionalGeneration
```
`qwen4_adapter.py` 解决的四个差异：
1. 标定只用纯文本（Qwen4 文本解码器 PTQ 不需要图像）；
2. `generate_model_forward` 用 Qwen4 文本解码器前向（含 PLE / hc_count / conv_mask），不用 Qwen3.5 的 VLM 融合前向；
3. `generate_decoder_layer` 只跑 40 个文本层；**MTP 层（`mtp.*`）保持 BF16，由后处理原样拷回**；
4. MoE 融合走自写 converter（Qwen4 router 使用 `config.norm_topk_prob`）。

### 3. 量化命令
```bash
docker exec -w /workspace/deploy q4quant bash -lc "msmodelslim quant \
  --model_type Qwen4-35B-A3B \
  --model_path /workspace/models/Qwen4-35B-A3B \
  --save_path  /workspace/models/Qwen4-35B-A3B-w8a8-mtp \
  --config_path /workspace/deploy/qwen4_w8a8.yaml \
  --device npu --trust_remote_code False"
```
日志末行应为 `===========SUCCESS===========`。

> **W8A8_DYNAMIC 是 data-free**：`LinearQuantProcessor.is_data_free()` 为真 ⇒ 没有标定前向，per_channel minmax 权重是 scale 唯一来源；
> 48 条中文校准集实际不参与计算（留着只为将来换静态量化）。`--device cpu` 不可行（单层前向 6.8s）。

### 4. PLE / Engram 的坑（会卡住 adapter）
PLE / Engram 是 43.2 GB 单张量表，checkpoint 按 128 个 `...ngram_embedding.shard_N.weight`（各 `[1250028,128]`）存放，
与模型里单个 `nn.Embedding.weight` 不匹配；父类加载会漏掉它。
处理：`patch(nn.Embedding.reset_parameters → no-op)` + `load_state_dict(strict=False)` + 标定阶段用零 stub 替换 `ple` 子层。
**PLE 权重不量化、原样 BF16 拷回**，对精度无影响。

### 5. 收尾（务必跑，否则产物不完整）
- `merge_missing.py`：把 40 层之外的 PLE 分片表 / MTP / embed / lm_head 从 BF16 原样拷回并标 FLOAT；
- `normalize_parts.py`：分片命名归一 + `index.json` 重建。
> 踩坑：第一版 merge 把**融合专家（64GB）**误当缺失张量拷回，产物变 136GB。修正后全量校验 = 0 重复键、仅 80 个融合 key 缺席。

## 产物自检（期望）
| 检查项 | 期望 |
|---|---|
| `quant_model_description.json` | **93,648 条** = 92,310 `W8A8_DYNAMIC` + 1,336 `FLOAT`（+ group_size/metadata） |
| 分片 | `quant_model_weights-00001..00020-of-00020.safetensors`，共 **20** 个 |
| 张量数 | **93,646**，无重复键（`index.json` 按真实分片重建） |
| 体积 | **81.4 GB**（BF16 113.7 GB → 省 28%；专家 int8、其余 BF16） |
| 命名 | 专家展开为 `model.language_model.layers.N.mlp.experts.{i}.{gate,up,down}_proj.weight(+_scale/_offset)` |
| 排除项 | `linear_attn`/HC/shared_expert/`mlp.gate`/`ple.*`/`mtp.*`/`visual.*`/`embed_tokens`/`lm_head` 均为 **FLOAT** |
| 融合专家 | 产物中 **0** 个 `mlp.experts.gate_up_proj|down_proj`（已被 per-expert 取代，属预期） |
| config 别名 | 4 个字段齐全（见 `patch_qwen4_config.py`） |

## 精度基线（验收锚点）
| 数据集 | BF16 | W8A8 |
|---|---:|---:|
| GSM8K 全量 1319 题 | 96.74%（1276） | **96.66%（1275）** |

⇒ W8A8 与 BF16 精度等价；v0.34.0rc1 服务实测 GSM8K 50 题 49–50/50、GPQA-Diamond answered-only 88.8%/87.1%（≈官方 86.9%，见主 README）。

## 说明
- 量化权重目录最终应包含：`config.json`、`quant_model_description.json`、20 个 `quant_model_weights-*.safetensors`、`index.json` 等（供 vLLM `--quantization ascend` 加载）。
- 量化脚本与配方为**本项目编写**（随本仓库许可证）；msmodelslim 与 Qwen4 权重请遵循各自上游许可证（见 `../THIRD_PARTY_NOTICES.md`）。
