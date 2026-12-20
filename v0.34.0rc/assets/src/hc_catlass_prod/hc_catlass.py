"""HC CATLASS bf16 GEMV fast path for Qwen4 GatedResidual (decode rows 1/4/6).

Loaded by the patched vllm/models/qwen4_exp/amd/hyperconnection.py (env Q4_HC_CATLASS).
`torch.ops.vllm.qwen4_exp_ascend_hc_catlass_{down,up}` are opaque custom ops whose
implementation chooses CATLASS BlockMmad kernels only when supported() (decode rows
1/4/6, bf16, contiguous ND weights) and otherwise calls F.linear, so the traced model
forward contains no shape-dependent Python branches (prefill / c8+ rows>16 fall back
to the regular Ascend MatMulV2 linear inside the op implementation).
"""
import importlib.util
import os

import torch
import torch.nn.functional as F

from vllm.utils.torch_utils import direct_register_custom_op

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "hc_ops.so")
_spec = importlib.util.spec_from_file_location("hc_ops", _SO)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def supported(x: torch.Tensor, weight: torch.Tensor, kind: str) -> bool:
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.dim() != 2 or weight.dim() != 2:
        return False
    if not x.is_contiguous() or not weight.is_contiguous():
        return False
    rows, k = x.shape
    n = weight.shape[0]
    # Decode shapes only (target verify M=6, draft M=1/M=4); prefill rows fall back to
    # linear to keep per-cudagraph output allocations small.
    # Weights are assumed ND bf16 (production weight_nz_mode=1 keeps bf16 ND).
    if rows not in (1, 4, 6) or weight.shape[1] != k:
        return False
    if kind == "down":
        return k % 1024 == 0 and n % 16 == 0 and n <= 2048
    return k == 256 and n % 256 == 0


def _down(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if supported(x, weight, "down"):
        return _mod.catlass_down(x, weight)
    return F.linear(x, weight)


def _down_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _up(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if supported(x, weight, "up"):
        return _mod.catlass_up(x, weight)
    return F.linear(x, weight)


def _up_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


if not hasattr(torch.ops.vllm, "qwen4_exp_ascend_hc_catlass_down"):
    direct_register_custom_op(
        op_name="qwen4_exp_ascend_hc_catlass_down",
        op_func=_down,
        fake_impl=_down_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )
if not hasattr(torch.ops.vllm, "qwen4_exp_ascend_hc_catlass_up"):
    direct_register_custom_op(
        op_name="qwen4_exp_ascend_hc_catlass_up",
        op_func=_up,
        fake_impl=_up_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )


def catlass_down(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_ascend_hc_catlass_down(x, weight)


def catlass_up(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_ascend_hc_catlass_up(x, weight)
