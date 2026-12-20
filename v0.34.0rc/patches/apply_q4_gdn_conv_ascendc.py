#!/usr/bin/env python3
"""C5: GDN spec-decode causal_conv1d_update AscendC replacement (env Q4_GDN_CONV_ASCENDC=1).

Append-only to vllm_ascend/attention/gdn.py (no anchors touched; surgical revert):
rebinds `causal_conv1d_update` to a wrapper that routes the spec-decode varlen
update call (max_query_len<=6, null_block_id=0, int32 contiguous indices,
bf16 dim=1024/state[*,8,1024]/weight[4,1024], out given, activation silu|None)
to the AscendC kernel in `/workspace/deploy/gdn_conv_custom/gdn_conv_ops.so`;
everything else / env off / kernel-unsupported -> original CANN/fla_npu op.

108 validation: bit-exact out+conv_state vs CANN across T=1..12, A=0/1/4/6/7,
varlen, zero-len, null_block, mixed pad, bias None, silu/None, strided x
1544/1552, strided out, padded state strides; NPUGraph capture+replay bit-eq.
Timing (graph 30x): T=6/nreq=1 CANN 10.6us -> 3.87us (bd256); T=48/nreq=8
12.3 -> 5.73us (bd512); T=192/nreq=32 18.5 -> 10.46us (bd512).

Usage: python3 apply_q4_gdn_conv_ascendc.py [--apply|--revert|--status]
"""
import ast, hashlib, os, sys
WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "attention", "gdn.py")
ASSET_DIR = os.environ.get("Q4_GDN_CONV_DIR", "/workspace/deploy/gdn_conv_custom")
BAK = ".orig_q4gdnconvasc"
TAG = "q4-gdn-conv-ascendc"
BEGIN = "# [%s] begin" % TAG
END = "# [%s] end" % TAG

BLOCK = '''# [q4-gdn-conv-ascendc] begin
# opt2 cannop-gdn C5: AscendC causal_conv1d_update replacement for GDN spec-decode (env Q4_GDN_CONV_ASCENDC=1).
try:
    import os as _q4ca_os
    import sys as _q4ca_sys
    _q4ca_dir = _q4ca_os.environ.get("Q4_GDN_CONV_DIR", "/workspace/deploy/gdn_conv_custom")
    if _q4ca_dir not in _q4ca_sys.path:
        _q4ca_sys.path.insert(0, _q4ca_dir)
    import gdn_conv_custom as _q4ca_mod
    _Q4_CA_ENABLED = bool(_q4ca_mod.ENABLED)
except Exception as _q4ca_e:  # pragma: no cover
    _q4ca_mod = None
    _Q4_CA_ENABLED = False
    print("[q4-gdn-conv-ascendc] install failed, fallback CANN: %s: %s" % (type(_q4ca_e).__name__, str(_q4ca_e)[:200]), flush=True)

if _Q4_CA_ENABLED and _q4ca_mod is not None:
    _Q4_ORIG_CAUSAL_CONV1D_UPDATE = causal_conv1d_update
    _Q4_CA_REASONS = set()

    def _q4_conv_reason(x, conv_state, weight, bias, activation, conv_state_indices,
                        num_accepted_tokens, query_start_loc, max_query_len, null_block_id, out):
        if x is None or conv_state is None or weight is None:
            return "missing_tensor"
        if conv_state_indices is None or num_accepted_tokens is None or query_start_loc is None:
            return "missing_varlen_args"
        if x.dtype != torch.bfloat16 or conv_state.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or (bias is not None and bias.dtype != torch.bfloat16):
            return "dtype"
        if x.ndim != 2 or x.shape[1] != 1024 or x.stride(-1) != 1:
            return "x_shape"
        if conv_state.ndim != 3 or conv_state.shape[1] != 8 or conv_state.shape[2] != 1024 or conv_state.stride(-1) != 1:
            return "state_shape"
        if tuple(weight.shape) != (4, 1024) or weight.stride(-1) != 1:
            return "weight_shape"
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != 1024 or bias.stride(0) != 1):
            return "bias_shape"
        if activation not in (None, "silu", "swish"):
            return "activation"
        if int(null_block_id) != 0:
            return "null_block_id"
        if max_query_len is None or int(max_query_len) < 0 or int(max_query_len) > 6:
            return "max_query_len"
        if conv_state_indices.dtype != torch.int32 or num_accepted_tokens.dtype != torch.int32 or query_start_loc.dtype != torch.int32:
            return "index_dtype"
        if conv_state_indices.dim() != 1 or num_accepted_tokens.dim() != 1 or query_start_loc.dim() != 1:
            return "index_ndim"
        if not (conv_state_indices.is_contiguous() and num_accepted_tokens.is_contiguous() and query_start_loc.is_contiguous()):
            return "index_contig"
        if query_start_loc.shape[0] != conv_state_indices.shape[0] + 1 or num_accepted_tokens.shape[0] != conv_state_indices.shape[0]:
            return "index_len"
        if out is None or out.shape != x.shape or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
            return "out"
        if x.device != conv_state.device or x.device != out.device or x.device != weight.device:
            return "device"
        return None

    def _q4_conv_update(x, conv_state, weight, bias=None, activation=None,
                        conv_state_indices=None, num_accepted_tokens=None, query_start_loc=None,
                        max_query_len=-1, null_block_id=0, block_idx_last_scheduled_token=None,
                        initial_state_idx=None, validate_data=False, out=None, **kwargs):
        if not kwargs and block_idx_last_scheduled_token is None and initial_state_idx is None:
            reason = _q4_conv_reason(x, conv_state, weight, bias, activation, conv_state_indices,
                                     num_accepted_tokens, query_start_loc, max_query_len, null_block_id, out)
            if reason is None:
                res = _q4ca_mod.conv_update(
                    x, conv_state, weight, bias, conv_state_indices, num_accepted_tokens,
                    query_start_loc, out, int(max_query_len), activation in ("silu", "swish"), -1)
                if res is not None:
                    return res
                reason = "ext-unsupported"
            if reason not in _Q4_CA_REASONS and len(_Q4_CA_REASONS) < 8:
                _Q4_CA_REASONS.add(reason)
                print("[q4-gdn-conv-ascendc] fallback to CANN op: %s" % reason, flush=True)
        return _Q4_ORIG_CAUSAL_CONV1D_UPDATE(
            x, conv_state, weight, bias=bias, activation=activation,
            conv_state_indices=conv_state_indices, num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc, max_query_len=max_query_len,
            null_block_id=null_block_id, block_idx_last_scheduled_token=block_idx_last_scheduled_token,
            initial_state_idx=initial_state_idx, validate_data=validate_data, out=out, **kwargs)

    causal_conv1d_update = _q4_conv_update
    print("[q4-gdn-conv-ascendc] wrapper installed (env Q4_GDN_CONV_ASCENDC=1)", flush=True)
# [q4-gdn-conv-ascendc] end
'''
MARKERS = (BEGIN, "def _q4_conv_update", "causal_conv1d_update = _q4_conv_update", END)

def _syntax_ok(t):
    try:
        ast.parse(t); return True, ""
    except SyntaxError as e:
        return False, str(e)

def _assets_ok():
    miss = []
    for f in ("gdn_conv_custom.py", "gdn_conv_ops.so"):
        p = os.path.join(ASSET_DIR, f)
        if not os.path.isfile(p): miss.append(p)
    return (not miss), miss

def status():
    src = open(FILE).read() if os.path.exists(FILE) else ""
    applied = all(m in src for m in MARKERS)
    aok, miss = _assets_ok()
    print("[%s] applied=%s assets=%s gdn_sha=%s" % (TAG, applied, aok, hashlib.sha256(src.encode()).hexdigest()[:16]))
    if miss: print("[%s] missing: %s" % (TAG, miss))
    return 0 if (applied and aok) else 1

def apply():
    src = open(FILE).read()
    if all(m in src for m in MARKERS):
        print("[%s] already applied" % TAG); return status()
    if any(m in src for m in MARKERS):
        print("[%s] PARTIAL state; refuse" % TAG); return 2
    if not _assets_ok()[0]:
        print("[%s] assets missing: %s; refuse" % (TAG, _assets_ok()[1])); return 3
    out = src
    if not out.endswith("\n"): out += "\n"
    out += "\n" + BLOCK
    ok, err = _syntax_ok(out)
    if not ok:
        print("[%s] REFUSE syntax %s" % (TAG, err)); return 4
    if not os.path.exists(FILE + BAK): open(FILE + BAK, "w").write(src)
    open(FILE, "w").write(out)
    print("[%s] appended conv wrapper block (AST ok)" % TAG)
    return status()

def revert():
    src = open(FILE).read()
    if not all(m in src for m in MARKERS):
        print("[%s] not applied" % TAG); return 0
    head, _, tail = src.partition("\n" + BEGIN)
    _, _, rest = tail.partition(END)
    out = (head + rest).rstrip("\n") + "\n"
    ok, err = _syntax_ok(out)
    if not ok:
        print("[%s] REFUSE revert syntax %s" % (TAG, err)); return 4
    open(FILE, "w").write(out)
    print("[%s] reverted" % TAG); return 0

if __name__ == "__main__":
    if "--revert" in sys.argv: sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv: sys.exit(status())
    sys.exit(apply())
