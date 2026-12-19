# 第三方来源与声明（THIRD_PARTY_NOTICES）

本仓库（`v0.34.0rc/` 目录）的 v0.34.0rc1 速度态 / 容量态复现指南基于以下开源工作。
**本仓库不重新分发下列项目的源码**（除另有说明）；请从各自上游获取并遵守其许可证。
本文档中出现的第三方名称仅用于说明来源与致谢。

## 1. ShabbyWhineYear/qwen4-ascend-dva-kv（Apache-2.0）
- 地址：https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv
- Pin commit：`1df3094b6993***`（2026-12-18，`main`；`git log` 全部 7 commits 见上游）
- 许可证：Apache License 2.0（见上游 `LICENSE`）
- 用途：**容量态**（§3）使用的 **QSA DVA 分层 KV** 运行栈：
  - `qsa_dva_plugin.py`（DVA KV 分层 / 多池 / 压缩模式的 monkeypatch 实现）
  - `csrc/` AscendC kernels（`qsa_dva_kernels.cpp`、`qsa_dva_launch.cpp`）+ `scripts/build_kernels.sh`（预编译 6 款 910B SoC）
  - 15 个 vLLM/vLLM-Ascend 源补丁（`scripts/apply_qwen4_opt_patches.py`）
  - `csrc/mf_accoffload_shim.c`（替换镜像中 0 字节的 `libmf_hybm_accoffload.so`）
  - `scripts/install_hooks.py`（hooks / shim / 补丁安装）
- 本仓库仅包含**安装与配置说明 + 本环境实测数字**，以及为安装流程所写的通用工具（`scripts/dva_switch.sh`）；
  不包含上游的 `qsa_dva_plugin.py`、`csrc/`、`scripts/` 源码。请从上游 pin commit 获取。
- 上游 README 引用：其核心思路来源为 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)；其配套量化权重为 ModelScope `ljynhhzw/Qwen4-35B-A3B-w4a8`；并借鉴 TurboQuant 正交 Walsh-Hadamard 旋转压缩与 RadixArk DFlash2。

## 2. CJYLZS/vllm-ascend-deepseek-v41-a2
- 地址：https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2
- Pin commit：`647299312ceef027f6b16820b0cd27f6a8f33925`（2026-12-18）
- 用途（调研参考，**未启用**）：
  - 其「KV cache 池」= **外部 DRAM 前缀池**（`AscendStoreConnector` + `memcache_hybrid 1.3.1` host_shm，默认 16GB/rank，通过 `--kv-transfer-config` 接入 vLLM v1 KV manager）。
    本项目实测：单独在 v3（无 DVA）上可跑通并显著改善前缀复用（21,575-token prompt 命中 TTFT −62%），
    但在 **DVA 容量态上不兼容**（`pool_worker.py:531` block-size assert），按决定**不启用**（PoC 未包含在本仓库；说明见 `v0.34.0rc/README.md` §3.5）。
  - 其 `--renderer-num-workers`、TP-shard QLI、`--enable-prompt-tokens-details` 等建议被评估/实测（renderer 无收益）；
  - PGO 镜像思路（CPython PGO）与本项目经验一并参考。
- 该仓库的许可证请以其上游仓库为准（本仓库未复制其代码）。

## 3. 其它致谢 / 引用
- **Qwen/Qwen4-35B-A3B**（模型）—— https://modelscope.cn/models/Qwen/Qwen4-35B-A3B
- **vLLM**（Apache-2.0）—— https://github.com/vllm-project/vllm
- **vLLM-Ascend**（Apache-2.0）—— https://github.com/vllm-project/vllm-ascend（镜像标签 `v0.34.0rc1-openeuler`）
- **RadixArk/Qwen4-35B-A3B-Dflash2** —— https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2（DFlash2 草稿模型；实测否证，未启用）
- **MiniMax-AI/MFlashKV** —— https://github.com/MiniMax-AI/MFlashKV（DVA 分层/稀疏 KV 卸载思路来源，qwen4-ascend-dva-kv 引用）
- **openai/gsm8k**（MIT）—— https://huggingface.co/datasets/openai/gsm8k
- **Idavidrein/gpqa**（GPQA-Diamond，CC-BY-4.0）—— https://huggingface.co/datasets/Idavidrein/gpqa
- **Qwen4-35B-A3B 官方 GPQA-Diamond ≈ 86.9%**（官方模型卡 / EvalScope 口径；w4a8 模型卡报「GPQA-Diamond 86.87% vs 原版 86.9%」）——仅作参照。

## 4. 关于本仓库内代码
- `v0.34.0rc/patches/*.py`（C3–C20 的 12 个补丁 + `apply_p1b_v034.py`）为**本项目编写**的幂等源补丁脚本（适用于 vllm 0.34.0 / vllm-ascend 0.34.0rc1；升级版本后请校验）。
- `v0.34.0rc/scripts/*.py` 为**本项目编写**的基准/评测脚本（`bench.py`、`bench_conc.py`、`eval_bench.py`、`gsm8k_smoke.py`、`smoke_test.py`、`smoke_moe.py` 等）。
- `v0.34.0rc/configs/*` 为**本项目**的启动参数示例（已脱敏为占位符）。
- 上述文件的许可证：**随本仓库（与仓库顶层一致；未声明时按 Apache-2.0 提供）**。
- 外部依赖的许可证：见 §1–§3（请遵守上游许可证；如需再分发上游代码，请附带其 LICENSE/NOTICE 与原始声明）。

## 5. 免责 / 说明
- 本指南基于 2026-12-19 的实测环境撰写（单机 8×910B4 32GB、vllm-ascend v0.34.0rc1、CANN 9.3.0.P257、HDK 26.2.RC1）。
- 文中所有数字均为该环境实测（同机单变量 A/B，`temperature=0`，thinking off，512 token 输出）；不同硬件/固件/版本可能不同。
- **脱敏**：文中所有 IP（含 `192.0.2.x`）、网卡名、主机名、路径均为示例占位符；不包含真实环境凭证。
- 若使用第三方仓库，请以其上游 README 的最新说明为准。
