"""Qwen4 RG (router gate) + shared-expert down_proj CATLASS GEMM fast path
(env Q4_RG_SHARED_CATLASS=1; default off -> byte-identical original path).

Two custom ops (direct_register_custom_op, PrivateUse1):
  q4_rg_gate_gemm(x [M,2048] bf16, w [385,2048] bf16, w_pad [416,2048] bf16)
      -> [M,416] fp32   (catlass NT32 bd13 fp32-out kernel on padded weight; caller slices [:,:385])
      fallback (rows>16 / unsupported): torch.mm(x, w_pad.t(), out_dtype=fp32)  (same [M,416] fp32)
  q4_sm_down_gemm(x [M,64] bf16, w [2048,64] bf16) -> [M,2048] bf16
      (catlass NT256 bd8; fallback F.linear)

108 evidence (device1, graph N=64 distinct weights, events/10N):
  RG: torch.mm(out_dtype=fp32) cold 8.27us -> catlass 4.36us (0.53x) ; BIT-EXACT vs torch.mm (max_abs=0, neq=0; rows 1 & 6)
  shared_down: F.linear cold 3.40us -> catlass 2.38us (0.70x) ; BIT-EXACT vs F.linear (max_abs=0, neq=0)
  NPUGraph capture/replay of both ops: bit-equal.
"""
import importlib.util
import os

import torch
import torch.nn.functional as F

ENABLED = os.environ.get("Q4_RG_SHARED_CATLASS", "0") == "1"
_RG_PAD_N = 416
_RG_N = 385
_RG_K = 2048
_SM_N = 2048
_SM_K = 64
_MT_MAX_ROWS = 64  # [R11 M6] rows 17..64 -> catlass M-tile 32 path for RG gate/proj (bit-exact vs torch.mm)
_HC = None
_LOGGED = set()
_SO_CANDIDATES = (
    os.environ.get("Q4_RG_SHARED_SO", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "hc_sm_gemm_ops.so"),
    "/workspace/deploy/rg_shared_custom/hc_sm_gemm_ops.so",
)


def _hc():
    global _HC
    if _HC is None:
        path = next((p for p in _SO_CANDIDATES if p and os.path.isfile(p)), None)
        if path is None:
            raise RuntimeError("hc_sm_gemm_ops.so not found")
        spec = importlib.util.spec_from_file_location("aiv_probe", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _HC = mod
    return _HC


def _log_once(tag, msg):
    if tag not in _LOGGED:
        _LOGGED.add(tag)
        print("[q4-rg-shared-catlass] %s" % msg, flush=True)


def _rg_supported(x, w, w_pad):
    return (
        w is not None and w.dtype == torch.bfloat16 and w.dim() == 2
        and int(w.shape[0]) == _RG_N and int(w.shape[1]) == _RG_K
        and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
        and 1 <= int(x.size(0)) <= _MT_MAX_ROWS and int(x.size(1)) == _RG_K
        and w_pad is not None and w_pad.dtype == torch.bfloat16 and w_pad.dim() == 2
        and w_pad.is_contiguous() and int(w_pad.shape[0]) == _RG_PAD_N
        and int(w_pad.shape[1]) == _RG_K
    )


def _rg_impl(x: torch.Tensor, w: torch.Tensor, w_pad: torch.Tensor) -> torch.Tensor:
    if not ENABLED:
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    if _rg_supported(x, w, w_pad):
        try:
            rows = int(x.size(0))
            out = torch.empty(rows, _RG_PAD_N, dtype=torch.float32, device=x.device)
            if rows <= 16:
                _hc().hc_sm_gemm(x, w_pad, out, 1, 13)
            else:
                # [R11 M6] rows 17..64: catlass M-tile 32 (bit-exact vs torch.mm; -3.5us@24 / -2.7us@48)
                _hc().hc_sm_gemm_mt(x, w_pad, out, 1, 32, 0)
            _log_once("active", "active: rows=%d" % rows)
            return out
        except Exception as e:  # noqa: BLE001
            _log_once("err", "catlass failed, fallback torch.mm: %s: %s"
                      % (type(e).__name__, str(e)[:160]))
    # fallback: torch.mm on the padded weight -> [rows, 416] fp32 (extra cols are zeros)
    base = w_pad if w_pad is not None else w
    n = int(base.shape[0])
    out = torch.mm(x, base.t(), out_dtype=torch.float32)
    if n != _RG_PAD_N:
        out = F.pad(out, (0, _RG_PAD_N - n))
    if not _rg_supported(x, w, w_pad):
        _log_once("fallback", "fallback: rows=%d k=%d" % (int(x.size(0)), int(x.size(1))))
    return out


def _rg_fake(x: torch.Tensor, w: torch.Tensor, w_pad: torch.Tensor) -> torch.Tensor:
    ok = (
        ENABLED and w is not None and w.dtype == torch.bfloat16 and w.dim() == 2
        and int(w.shape[0]) == _RG_N and int(w.shape[1]) == _RG_K
        and x.dtype == torch.bfloat16 and int(x.size(1)) == _RG_K
    )
    n = _RG_PAD_N if ok else int(w.shape[0])
    return x.new_empty((int(x.shape[0]), n), dtype=torch.float32)


def _sm_supported(x, w):
    return (
        x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
        and 1 <= int(x.size(0)) <= _MT_MAX_ROWS and int(x.size(1)) == _SM_K
        and w is not None and w.dtype == torch.bfloat16 and w.dim() == 2
        and w.is_contiguous() and int(w.shape[0]) == _SM_N and int(w.shape[1]) == _SM_K
    )


def _sm_impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if not ENABLED:
        return F.linear(x, w)
    if _sm_supported(x, w):
        try:
            rows = int(x.size(0))
            out = torch.empty(rows, _SM_N, dtype=torch.bfloat16, device=x.device)
            if rows <= 16:
                _hc().hc_sm_gemm(x, w, out, 7, 8)
            else:
                # [R12] shared-down rows 17-64: catlass M-tile (bit-exact eq max=0; -1.06us@24 / -1.04us@48)
                _hc().hc_sm_gemm_mt(x, w, out, 7, 32 if rows <= 32 else 48, 0)
            _log_once("sm_active", "shared-down active: rows=%d" % rows)
            return out
        except Exception as e:  # noqa: BLE001
            _log_once("sm_err", "shared-down catlass failed, fallback F.linear: %s: %s"
                      % (type(e).__name__, str(e)[:160]))
    _log_once("sm_fallback", "shared-down fallback: rows=%d k=%d" % (int(x.size(0)), int(x.size(1))))
    return F.linear(x, w)


def _sm_fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.new_empty((int(x.shape[0]), int(w.shape[0])))


_PROJ_PAD_CACHE = {}


def _proj_pad(w):
    """[416,2048] bf16 zero-padded copy of w [385,2048] (cached by data_ptr)."""
    key = (int(w.data_ptr()), int(w.device.index or 0))
    pad = _PROJ_PAD_CACHE.get(key)
    if pad is None:
        pad = torch.zeros((_RG_PAD_N, _RG_K), dtype=torch.bfloat16, device=w.device)
        pad[:_RG_N].copy_(w.detach())
        _PROJ_PAD_CACHE[key] = pad
    return pad


def _proj_supported(x, w):
    return (
        w is not None and w.dtype == torch.bfloat16 and w.dim() == 2
        and int(w.shape[0]) == _RG_N and int(w.shape[1]) == _RG_K and w.is_contiguous()
        and x.dtype == torch.bfloat16 and x.dim() == 2
        and 1 <= int(x.size(0)) <= _MT_MAX_ROWS and int(x.size(1)) == _RG_K
    )


def _proj_impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # merged router+shared-gate_up proj: x [rows,2048] bf16 @ w[385,2048]^T -> [rows,416] fp32
    if not ENABLED:
        return F.pad(torch.mm(x, w.t(), out_dtype=torch.float32), (0, _RG_PAD_N - _RG_N))
    if _proj_supported(x, w):
        pad = _proj_pad(w)
        try:
            rows = int(x.size(0))
            out = torch.empty(rows, _RG_PAD_N, dtype=torch.float32, device=x.device)
            if rows <= 16:
                _hc().hc_sm_gemm(x, pad, out, 1, 13)
            else:
                # [R11 M6] rows 17..64: catlass M-tile 32 (bit-exact vs torch.mm; -3.5us@24 / -2.7us@48)
                _hc().hc_sm_gemm_mt(x, pad, out, 1, 32, 0)
            _log_once("proj_active", "proj active: rows=%d" % rows)
            return out
        except Exception as e:  # noqa: BLE001
            _log_once("proj_err", "proj catlass failed, fallback mm: %s: %s" % (type(e).__name__, str(e)[:160]))
            return torch.mm(x, pad.t(), out_dtype=torch.float32)
    pad = _proj_pad(w) if (w is not None and w.dtype == torch.bfloat16 and w.dim() == 2
                           and int(w.shape[0]) == _RG_N and int(w.shape[1]) == _RG_K) else None
    if pad is None:
        out = torch.mm(x, w.t(), out_dtype=torch.float32)
        if int(w.shape[0]) != _RG_PAD_N:
            out = F.pad(out, (0, _RG_PAD_N - int(w.shape[0])))
        return out
    _log_once("proj_fallback", "proj fallback: rows=%d" % int(x.size(0)))
    return torch.mm(x, pad.t(), out_dtype=torch.float32)


def _proj_fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.new_empty((int(x.shape[0]), _RG_PAD_N), dtype=torch.float32)


def _register():
    from vllm.utils.torch_utils import direct_register_custom_op
    if not hasattr(torch.ops.vllm, "q4_rg_gate_gemm"):
        direct_register_custom_op(
            op_name="q4_rg_gate_gemm", op_func=_rg_impl, fake_impl=_rg_fake,
            mutates_args=[], dispatch_key="PrivateUse1",
        )
    if not hasattr(torch.ops.vllm, "q4_sm_down_gemm"):
        direct_register_custom_op(
            op_name="q4_sm_down_gemm", op_func=_sm_impl, fake_impl=_sm_fake,
            mutates_args=[], dispatch_key="PrivateUse1",
        )
    if not hasattr(torch.ops.vllm, "q4_rg_proj_gemm"):
        direct_register_custom_op(
            op_name="q4_rg_proj_gemm", op_func=_proj_impl, fake_impl=_proj_fake,
            mutates_args=[], dispatch_key="PrivateUse1",
        )


if ENABLED:
    try:
        _register()
    except Exception as _e:  # pragma: no cover
        print("[q4-rg-shared-catlass] op registration failed: %s: %s"
              % (type(_e).__name__, str(_e)[:160]), flush=True)


def rg_gate_gemm(x, w, w_pad):
    return torch.ops.vllm.q4_rg_gate_gemm(x, w, w_pad)


def sm_down_gemm(x, w):
    return torch.ops.vllm.q4_sm_down_gemm(x, w)


def rg_proj_gemm(x, w):
    return torch.ops.vllm.q4_rg_proj_gemm(x, w)


def build_gate_pad(layer):
    """Build layer._q4_gate_w_pad ([416,2048] bf16, zero rows) once at weight-load time."""
    if not ENABLED:
        return
    if getattr(layer, "_q4_gate_w_pad", None) is not None:
        return
    w = getattr(layer, "weight", None)
    if w is None or getattr(w, "dtype", None) != torch.bfloat16 or w.ndim != 2 or w.device.type == "meta":
        return
    if int(w.shape[0]) != _RG_N or int(w.shape[1]) != _RG_K:
        return
    with torch.no_grad():
        pad = torch.zeros((_RG_PAD_N, _RG_K), dtype=w.dtype, device=w.device)
        pad[:_RG_N].copy_(w.detach())
    layer.register_buffer("_q4_gate_w_pad", pad, persistent=False)


def install_pad_wrap(g):
    """Wrap UnquantizedLinearMethod.process_weights_after_loading to build the gate pad."""
    if not ENABLED:
        return
    agl = g.get("AscendGateLinear")
    uql = g.get("UnquantizedLinearMethod")
    if agl is None or uql is None:
        return
    orig = getattr(uql, "process_weights_after_loading", None)
    if orig is None or getattr(orig, "_q4rs_wrapped", False):
        return
    import functools

    @functools.wraps(orig)
    def wrapped(self, layer):
        orig(self, layer)
        try:
            if isinstance(layer, agl):
                build_gate_pad(layer)
        except Exception as e:  # noqa: BLE001
            _log_once("pad_err", "gate pad build failed: %s: %s" % (type(e).__name__, str(e)[:120]))
    wrapped._q4rs_wrapped = True
    uql.process_weights_after_loading = wrapped
