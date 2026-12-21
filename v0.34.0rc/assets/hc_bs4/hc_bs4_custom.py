"""Round-10 P0-3: HC GEMV bs>=4 (M=24/48) — bf16 CATLASS GEMV with M-tile loop (aiv_probe hc_gemv_mt).

Baseline (candB hc_catlass.supported): rows in (1,4,6) -> catlass GEMV; everything else ->
F.linear (MatMulV2) -> trace: c4 down 1.41 + up 1.01 = 2.42ms/step; c8 1.61 + 1.08 = 2.69ms/step
(vs c1 catlass 1.03 + 0.98 = 2.01).

This module registers opaque custom ops q4_hc_catlass_down2 / q4_hc_catlass_up2 used in
hyperconnection's `_hc_catlass` branch, dispatching INSIDE the op impl (no shape branch traced):
  rows in (1,4,6) & candB supported      -> candB catlass_down/up        (c1 path unchanged)
  rows <= 64 & aligned shape             -> aiv_probe hc_gemv_mt (M-tile 16 if rows<=16 else 32)
  otherwise                              -> F.linear (prefill / big rows unchanged)
env Q4_HC_BS4: default 1 (on); =0 disables the MT kernel (falls to candB/F.linear = baseline).

Numerics: bf16 BlockMmad with fp32 accumulate -> bf16 out (same contract as candB / F.linear).
"""
import importlib.util
import os

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

ENABLED = os.environ.get("Q4_HC_BS4", "1") == "1"
_CATLASS = None
_MOD = None
_MT_MAX_ROWS = 64
_LOG = set()

_SO_CANDIDATES = (
    os.environ.get("Q4_HC_BS4_SO", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "hc_bs4_ops.so"),
    "/workspace/deploy/hc_bs4/hc_bs4_ops.so",
)


def _log_once(tag, msg):
    if tag not in _LOG:
        _LOG.add(tag)
        print("[q4-hc-bs4] " + msg, flush=True)


def set_catlass(cc):
    global _CATLASS
    _CATLASS = cc


def _mod():
    global _MOD
    if _MOD is None:
        path = next((p for p in _SO_CANDIDATES if p and os.path.isfile(p)), None)
        if path is None:
            raise RuntimeError("hc_bs4_ops.so not found")
        spec = importlib.util.spec_from_file_location("aiv_probe", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def _cc_down(x, w):
    cc = _CATLASS
    if cc is not None:
        try:
            return cc.catlass_down(x, w)
        except Exception:  # noqa: BLE001
            pass
    return F.linear(x, w)


def _cc_up(x, w):
    cc = _CATLASS
    if cc is not None:
        try:
            return cc.catlass_up(x, w)
        except Exception:  # noqa: BLE001
            pass
    return F.linear(x, w)


def _supported_base(x, weight, kind):
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.dim() != 2 or weight.dim() != 2 or not x.is_contiguous() or not weight.is_contiguous():
        return False
    rows, k = int(x.shape[0]), int(x.shape[1])
    if int(weight.shape[1]) != k:
        return False
    if rows not in (1, 4, 6):
        return False
    n = int(weight.shape[0])
    if kind == "down":
        return k % 1024 == 0 and n % 16 == 0 and n <= 2048
    return k == 256 and n % 256 == 0


def _mt_supported(x, weight, kind):
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.dim() != 2 or weight.dim() != 2 or not x.is_contiguous() or not weight.is_contiguous():
        return False
    rows, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if int(weight.shape[1]) != k:
        return False
    if rows <= 0 or rows > _MT_MAX_ROWS:
        return False
    if kind == "down":
        return k % 1024 == 0 and n % 16 == 0 and n <= 2048
    # [R12] up: MT48 covers rows 17-48 (108: rows 24 mt48 6.37 < mt32 6.83; rows 48 mt48 7.11 < F.linear 7.71)
    if rows > 48:
        return False
    return k == 256 and n % 256 == 0


def _pick_mt(rows, kind):
    if rows <= 16:
        return 16
    if kind == "up":
        # [R12] rows 17-48 -> MT48 kernel (bitwise eq vs F.linear; -0.46us@24 / -0.60us@48)
        return 48
    if rows <= 32:
        return 32
    if rows <= 50:
        return 48
    return 32


def _down2_impl(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    try:
        if not ENABLED:
            return _cc_down(x, weight)
        if _supported_base(x, weight, "down"):
            return _cc_down(x, weight)
        if _mt_supported(x, weight, "down"):
            rows, n = int(x.shape[0]), int(weight.shape[0])
            out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
            mt = _pick_mt(rows, "down")
            _mod().hc_gemv_mt(x, weight, out, 0, mt, 0)
            _log_once("mt_down", "mt down active rows=%d mt=%d" % (rows, mt))
            return out
    except Exception as e:  # noqa: BLE001
        _log_once("err_down", "down2 fallback: %s: %s" % (type(e).__name__, str(e)[:120]))
    return F.linear(x, weight)


def _up2_impl(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    try:
        if not ENABLED:
            return _cc_up(x, weight)
        # [R11 c1-up tune] rows<=32 (incl c1 rows 1/4/6) -> our up kernel (bdim=20 default) which is
        # ~0.7us/boundary faster than candB catlass_up on cold weights, bitwise identical (max=0).
        if _mt_supported(x, weight, "up"):
            rows, n = int(x.shape[0]), int(weight.shape[0])
            out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
            mt = _pick_mt(rows, "up")
            _mod().hc_gemv_mt(x, weight, out, 1, mt, 0)
            _log_once("mt_up", "mt up active rows=%d mt=%d" % (rows, mt))
            return out
        if _supported_base(x, weight, "up"):
            return _cc_up(x, weight)
    except Exception as e:  # noqa: BLE001
        _log_once("err_up", "up2 fallback: %s: %s" % (type(e).__name__, str(e)[:120]))
    return F.linear(x, weight)


def _down2_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _up2_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _register():
    ops = (
        ("q4_hc_catlass_down2", _down2_impl, _down2_fake),
        ("q4_hc_catlass_up2", _up2_impl, _up2_fake),
    )
    for name, impl, fake in ops:
        if hasattr(torch.ops.vllm, name):
            continue
        direct_register_custom_op(op_name=name, op_func=impl, fake_impl=fake,
                                  mutates_args=[], dispatch_key="PrivateUse1")


if ENABLED:
    try:
        _register()
    except Exception as _e:  # pragma: no cover
        print("[q4-hc-bs4] op registration failed: %s: %s" % (type(_e).__name__, str(_e)[:160]), flush=True)
