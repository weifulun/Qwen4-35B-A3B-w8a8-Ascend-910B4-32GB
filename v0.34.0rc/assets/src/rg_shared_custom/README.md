# RG / shared-down small-GEMM catlass 源码（`hc_sm_gemm_ops.so`）

本目录是容量态第四轮（Round-4）引入的小 GEMM 快路径 **`hc_sm_gemm_ops.so`（pybind 模块名 `aiv_probe`）** 的完整源码，
可自行重新编译（**TP4 等不同切分场景必须按自己的 shape 重编，见 §3**）。

## 1. 组件

| 文件 | 作用 |
|---|---|
| `hc_gemv_variants.cpp` | 设备侧 kernel：`LaunchHcSmGemm` 的 catlass `BlockMmad` 小 GEMM 变体（`DEF_SM_GEMM_KERNEL`：`nt16k1024_f32` / `nt32k1024_f32` / `nt16k1024_bf` / `nt32k1024_bf` / `nt16k512_bf` / `nt32k512_bf` / `nt128k64_bf` / `nt256k64_bf` / `nt16k64_bf`）；同文件还含 HC GEMV / int8 等实验 kernel（未用） |
| `probe_host.cpp` | 主机的 pybind11 封装（`hc_sm_gemm(x, weight, out, variant, block_dim)` 等；`TORCH_EXTENSION_NAME=aiv_probe`） |
| `probe_kernels.*` / `hc_aiv_kernels.*` / `hc_mix_probe.cpp` / `probe_aic.cpp` / `probe_mix.cpp` | 同扩展里的其它 probe kernel（保留以便一起编译；本路径不使用） |
| `CMakeLists.txt` | `ascendc_library(aiv_probe STATIC ...)`；include `/vllm-workspace/vllm-ascend/csrc/third_party/catlass/include`，`CATLASS_ARCH=2201`（910B4/A2）、`SOC_VERSION=ascend910b4` |
| `build.sh` | 一键构建：cmake 编静态库 → g++ 链成 `hc_sm_gemm_ops.so`（见 §2） |

运行时对应的 Python 侧封装在 [`../../assets/rg_shared_custom/rg_shared_custom.py`](../../rg_shared_custom/rg_shared_custom.py)（注册 `torch.ops.vllm.q4_rg_gate_gemm` / `q4_sm_down_gemm`；env `Q4_RG_SHARED_CATLASS=1` 打开，默认 off 走原路径）。
主机侧补丁脚本是 [`../../patches/apply_q4_rg_shared_catlass.py`](../../patches/apply_q4_rg_shared_catlass.py)（改 `fused_moe/gate_linear.py`、`fused_moe/shared_experts.py`；`--apply/--revert/--status`）。

**本仓预编译的 `assets/rg_shared_custom/hc_sm_gemm_ops.so`（sha256 `c3c699d5…`）只对应 TP8 的 shape**：
- RG：`x [M,2048] bf16 × w [385,2048] bf16` → pad 权重 `[416,2048]` → **variant 1**（NT32 K1024 fp32-out）→ `[M,416] fp32`，调用方切 `[:, :385]`；rows 支持 `1..16`；
- shared-down：`x [M,64] bf16 × w [2048,64] bf16` → **variant 7**（NT256 K64 bf16）→ `[M,2048]`；rows 支持 `1..16`；
- 不满足条件的 rows/shape → `rg_shared_custom.py` 内的 guard 自动回退原 `torch.mm(out_dtype=fp32)` / `F.linear`（不会崩）；所以 TP4 直接装旧 `.so` 只会「静默走回退、无收益」。

## 2. 编译（同镜像容器内）

```bash
# 在 vllm-ascend 容器内（CANN 9.3.0.P257 + torch 2.10.0 + torch_npu 2.10.0.post7，catlass 头在
# /vllm-workspace/vllm-ascend/csrc/third_party/catlass/include）
cd /workspace/deploy/rg_shared_custom_src
bash build.sh . /workspace/deploy/rg_shared_custom          # 产出 hc_sm_gemm_ops.so
python3 -c "import importlib.util as u; s=u.spec_from_file_location('aiv_probe','/workspace/deploy/rg_shared_custom/hc_sm_gemm_ops.so'); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.hc_sm_gemm)"
```
把 `rg_shared_custom.py` 和 `hc_sm_gemm_ops.so` 放同一个目录（默认 `/workspace/deploy/rg_shared_custom/`；也可用 `Q4_RG_SHARED_SO` 指到 .so 路径），并设
`export Q4_RG_SHARED_CATLASS=1`。启动日志应出现 `[q4-rg-shared-catlass] wrapper installed` 与
`proj active: rows=16` / `shared-down active: rows=16`（命中）；`fallback: rows=16384` 为 prefill 回退（正常）。

## 3. TP4 等不同切分：改 shape / tile 后重编

TP4（4 卡）下单 rank 的 K/N 与 TP8 不同（例如隐藏维/门控输出按 4 份切分），旧 `.so` 的 guard 不会命中 → 回退无收益。
要让快路径在 TP4 生效：

1. **量出本机单 rank 的实际 shape**（RG 的 `K, N_gate` 与 shared-down 的 `K, N_sm`；可从 `gate_linear.py` / `shared_experts.py`
   的权重形状或一次 trace 读出；参考 TP8：RG `K=2048, N=385`（pad 416），shared-down `K=64, N=2048`）。
2. **改 `rg_shared_custom.py` 的常量与 guard**：`_RG_N`、`_RG_K`、`_RG_PAD_N`（N 向上取到 16/32 倍数）、`_SM_N`、`_SM_K`，
   以及 `_rg_supported` / `_sm_supported` 里的 shape 断言；pad 构建 `build_gate_pad` 会自动按 `_RG_PAD_N` 建。
3. **选/加 catlass tile 变体**（`hc_gemv_variants.cpp`）：`DEF_SM_GEMM_KERNEL(NAME, L1K, NT, L0K, CELEM)` 中
   `L1K` 应整除 K（且 ≤ K）、`NT` 整除/覆盖 N 的 16（bf16）或 32（fp32-out）对齐块、`L0K` 为 L1K 的约数；
   可复用已有 9 个变体或 `DEF_SM_GEMM_KERNEL` 新增（并在 `LaunchHcSmGemm` switch 与 `rg_shared_custom.py` 的 `variant` 选择处对应）。
4. **重编**：`bash build.sh . <out_dir>`（在 TP4 节点/容器里编译；`SOC_VERSION=ascend910b4` 不变）。
5. **验证**：对拍 `torch.mm(out_dtype=fp32)`（RG）/ `F.linear`（shared-down）应 bit-exact（TP8 上 108 实测 max_abs=0, neq=0）；
   检查启动日志 `proj active` / `shared-down active` / `fallback` 行；跑 bench/GSM/needle/verify。
   注意 NPUGraph capture 与 `torch.compile(fullgraph=True)` 下该 custom op 需保持 shape 泛化（frozen 常量要慎改）。

> 补充：rows 支持范围由 `rg_shared_custom.py` guard 决定（TP8 用 `1..16`；大 rows 如 prefill 16384 走 fallback）；
> 若想扩大 rows 范围，需要同时调 `L1`/`L0` tile 与 guard 上限并重测。

## 4. 参考

- `../../README.md §3.6/§3.7`：RG/shared 小 GEMM 的实测（TP8：RG catlass 4.36µs vs torch.mm 8.27µs，−0.16ms/step；
  shared-down 2.38 vs 3.40µs，−0.042ms/step；bit-exact）。
- `../../patches/apply_q4_rg_shared_catlass.py`：主机侧打补丁与 env 开关。
