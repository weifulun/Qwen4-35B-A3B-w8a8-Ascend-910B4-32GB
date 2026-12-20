"""C5: Qwen4 GDN decode causal_conv1d_update custom AscendC kernel (env Q4_GDN_CONV_ASCENDC=1).

Kernel contract (validated bit-exact vs CANN/fla_npu on 108):
  dim=1024, width=4, state_len=8, bf16, Ti<=6/request, null_block_id=0,
  out written in place; cidx==0 or Ti<=0 skip. x/out may be strided rows
  (C17 merged-proj layout), state [slots,8,1024] strided rows allowed.
"""
import importlib.util
import os

import torch

ENABLED = os.environ.get("Q4_GDN_CONV_ASCENDC", "0") == "1"
_SO = os.environ.get("Q4_GDN_CONV_SO", "/workspace/deploy/gdn_conv_custom/gdn_conv_ops.so")
_EXT = None
_LOG = {"used": 0, "reasons": set()}


def _ext():
    global _EXT
    if _EXT is None:
        spec = importlib.util.spec_from_file_location("gdn_conv_ops", _SO)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
    return _EXT


def _log_reason(tag, msg):
    if tag not in _LOG["reasons"] and len(_LOG["reasons"]) < 8:
        _LOG["reasons"].add(tag)
        print(msg, flush=True)


def conv_update(x, state, weight, bias, idx, acc, qsl, out, max_query_len, silu, block_d=-1):
    """Returns out (in place) on success, None if unsupported (caller falls back)."""
    if not ENABLED:
        return None
    if bias is None:
        bias = _zero_bias(x.device)
    try:
        ret = _ext().gdn_conv_update_forward(
            x, state, weight, bias, idx, acc, qsl, out,
            int(max_query_len), 1 if silu else 0, int(block_d))
    except Exception as e:
        _log_reason("ext-error", "[q4-gdn-conv-ascendc] ext error, fallback CANN: %s: %s"
                    % (type(e).__name__, str(e)[:160]))
        return None
    if ret is None:
        return None
    if _LOG["used"] == 0:
        print("[q4-gdn-conv-ascendc] active: T=%d nreq=%d dim=1024 x_stride=%d out_stride=%d silu=%s"
              % (int(x.shape[0]), int(idx.shape[0]), int(x.stride(0)), int(out.stride(0)),
                 bool(silu)), flush=True)
    _LOG["used"] += 1
    return out


_ZERO_BIAS = {}


def _zero_bias(device):
    z = _ZERO_BIAS.get(device)
    if z is None:
        z = torch.zeros(1024, dtype=torch.bfloat16, device=device)
        _ZERO_BIAS[device] = z
    return z
