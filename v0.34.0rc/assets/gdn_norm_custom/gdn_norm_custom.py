"""Qwen4 GDN post-norm custom op: gated RMSNorm with strided z (env Q4_GDN_NORM_CUSTOM=1).

Custom op `torch.ops.vllm.q4_gdn_gated_norm_out`:
  x [T,H,D=128] bf16 contiguous (GDN core_attn_out), z [T,H,D] bf16 with token
  stride zStride0 (C17 merged-proj slice), weight [D] bf16, eps,
  norm_before_gate=True, group_size=None, bias=None, activation silu|sigmoid.
Returns contiguous [T, H*D] bf16. Supported contract -> AscendC kernel
(gdn_norm_ops.so, reads z strided, no z flatten copy); else / env off -> exact
fallback to the original Triton `layer_norm_fwd_npu` path.
"""
import importlib.util
import os

import torch

ENABLED = os.environ.get("Q4_GDN_NORM_CUSTOM", "0") == "1"
_SO = os.environ.get("Q4_GDN_NORM_SO", "/workspace/deploy/gdn_norm_custom/gdn_norm_ops.so")
_EXT = None
_LOGGED = set()


def _ext():
    global _EXT
    if _EXT is None:
        spec = importlib.util.spec_from_file_location("gdn_norm_ops", _SO)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
    return _EXT


def _log_once(tag, msg):
    if tag not in _LOGGED:
        _LOGGED.add(tag)
        print(msg, flush=True)


def _supported(x, z, weight, eps, norm_before_gate, group_size, act_code, has_bias, has_z):
    return (
        ENABLED and has_z and not has_bias and group_size == -1 and norm_before_gate
        and act_code in (0, 1) and x.dim() == 3 and z.shape == x.shape
        and x.dtype == torch.bfloat16 and z.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16 and weight.dim() == 1 and weight.numel() == 128
        and x.shape[2] == 128 and 1 <= x.shape[1] <= 8
        and x.is_contiguous() and z.stride(2) == 1 and z.stride(1) == 128
        and z.stride(0) >= x.shape[1] * 128
    )


def _fallback(x, z, weight, bias, eps, norm_before_gate, group_size, act_code, has_bias, has_z):
    from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
    x_shape = x.shape
    x2 = x.reshape(-1, x_shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    z2 = None
    if has_z:
        z2 = z.reshape(-1, x_shape[-1])
        if z2.stride(-1) != 1:
            z2 = z2.contiguous()
    w = weight.contiguous()
    b = bias.contiguous() if has_bias else None
    gs = None if group_size < 0 else int(group_size)
    y, _, _ = layer_norm_fwd_npu(
        x2, w, b, float(eps), z=z2, group_size=gs,
        norm_before_gate=norm_before_gate, is_rms_norm=True,
        activation="silu" if act_code == 0 else "sigmoid",
    )
    return y.reshape(x_shape[0], -1)


def _impl(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          eps: float, norm_before_gate: bool, group_size: int, act_code: int,
          has_bias: int, has_z: int) -> torch.Tensor:
    if _supported(x, z, weight, eps, norm_before_gate, group_size, act_code, has_bias, has_z):
        try:
            out = _ext().gdn_gated_norm_forward(
                x, z, weight, float(eps), 1 if act_code == 0 else 0, -1)
            if out is not None:
                return out
        except Exception as e:
            _log_once("ext", "[q4-gdn-norm-custom] ext failed, fallback Triton: %s: %s"
                      % (type(e).__name__, str(e)[:160]))
    return _fallback(x, z, weight, bias, eps, norm_before_gate, group_size,
                     act_code, has_bias, has_z)


def _fake(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          eps: float, norm_before_gate: bool, group_size: int, act_code: int,
          has_bias: int, has_z: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], x.shape[1] * x.shape[2]))


def _register():
    from vllm.utils.torch_utils import direct_register_custom_op
    if hasattr(torch.ops.vllm, "q4_gdn_gated_norm_out"):
        return
    direct_register_custom_op(
        op_name="q4_gdn_gated_norm_out",
        op_func=_impl,
        fake_impl=_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )


if ENABLED:
    try:
        _register()
    except Exception as _e:  # pragma: no cover
        print("[q4-gdn-norm-custom] op registration failed: %s: %s"
              % (type(_e).__name__, str(_e)[:160]), flush=True)


def norm_out(x, z, weight, bias, eps, norm_before_gate, group_size, act_code, has_bias, has_z):
    return torch.ops.vllm.q4_gdn_gated_norm_out(
        x, z, weight, bias, float(eps), bool(norm_before_gate), int(group_size),
        int(act_code), int(has_bias), int(has_z))
