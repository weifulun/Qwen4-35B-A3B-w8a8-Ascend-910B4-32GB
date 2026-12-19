#!/usr/bin/env python3
"""C17: merge GDN decode's two same-input projections (in_proj_qkvz + in_proj_ba).

vattn/gdn.py decode path (gqa_interleaved_layout=False, Qwen4) calls:
  mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)   # local rows: [256,256,512,512] = 1536
  ba, _         = self.in_proj_ba(hidden_states)     # local rows: [4,4] = 8
on the SAME hidden_states (30 GDN layers -> 60 GEMV calls/step).  Both linear
layers are unquantized FLOAT/bf16 ND weights in the W8A8 Qwen4 checkpoint.

This env-gated patch (`Q4_GDN_MERGED_PROJ=1`):
- after weight loading, builds `_q4_merged_proj_weight = cat([qkvz.weight, ba.weight], dim=0)`
  (local shard rows unchanged; output columns = [qkvz local | ba local]);
- in decode forward, runs ONE `nn.functional.linear` and splits the output into
  `(mixed_qkvz, ba)` at the recorded local row boundaries, then reuses the
  existing qkvz split + `_split_ba_for_tp` logic.
- unquantized bf16/fp16/fp32 ND weights only; if unsupported dtype/layout/bias
  the merged buffer is not built and the original two-call path is used.

Usage: python3 apply_gdn_merged_proj.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "attention", "gdn.py")
BAK = ".orig_gdnmerged"
MARK = "[gdn-merged-proj]"

IMPORT_OLD = "from inspect import signature\n\nimport torch\n"
IMPORT_NEW = "from inspect import signature\n\nimport os  # [gdn-merged-proj]\nimport torch\n"

CONV_OLD = """    @wraps(process_weights_after_loading)
    def process_weights_and_pack(*args, **kwargs):
        result = process_weights_after_loading(*args, **kwargs)
        _pack_conv_weights(conv1d)
        _refresh_recurrent_gate_bias(layer)
        return result
"""
CONV_NEW = """    @wraps(process_weights_after_loading)
    def process_weights_and_pack(*args, **kwargs):
        result = process_weights_after_loading(*args, **kwargs)
        _pack_conv_weights(conv1d)
        _refresh_recurrent_gate_bias(layer)
        # [gdn-merged-proj] build merged qkvz+ba weight once loading is done
        _install_merged_gdn_proj(layer)
        return result
"""

HELPER = '''def _install_merged_gdn_proj(layer: nn.Module) -> None:
    """[gdn-merged-proj] build W_cat = [in_proj_qkvz; in_proj_ba] once weights are ready."""
    if os.environ.get("Q4_GDN_MERGED_PROJ", "0") != "1":
        return
    if getattr(layer, "_q4_merged_proj_weight", None) is not None:
        return
    qkvz = getattr(layer, "in_proj_qkvz", None)
    ba = getattr(layer, "in_proj_ba", None)
    if qkvz is None or ba is None:
        return
    wq = getattr(qkvz, "weight", None)
    wb = getattr(ba, "weight", None)
    if wq is None or wb is None:
        return
    if wq.device.type == "meta" or wb.device.type == "meta":
        return
    if wq.ndim != 2 or wb.ndim != 2:
        return
    if wq.dtype != wb.dtype or wq.device != wb.device or wq.shape[1] != wb.shape[1]:
        return
    if wq.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    if getattr(qkvz, "bias", None) is not None or getattr(ba, "bias", None) is not None:
        return
    with torch.no_grad():
        merged = torch.cat([wq.detach(), wb.detach()], dim=0).contiguous()
    layer.register_buffer("_q4_merged_proj_weight", merged, persistent=False)
    layer._q4_merged_qkvz_rows = int(wq.shape[0])
    layer._q4_merged_ba_rows = int(wb.shape[0])


'''
HELPER_ANCHOR = "def shard_gdn_heads_over_pcp(layer: nn.Module, parallel_config) -> None:\n"

HOOK_ANCHOR = """        quant_config=layer.quant_config,
        prefix=f"{prefix}.out_proj",
    )


def _normalize_causal_cache_indices"""
HOOK_NEW = """        quant_config=layer.quant_config,
        prefix=f"{prefix}.out_proj",
    )
    # [gdn-merged-proj] wrap in_proj post-load hooks to build the merged weight
    if os.environ.get("Q4_GDN_MERGED_PROJ", "0") == "1":
        for _proj_name in ("in_proj_qkvz", "in_proj_ba"):
            _proj_mod = getattr(layer, _proj_name, None)
            _qm = getattr(_proj_mod, "quant_method", None) if _proj_mod is not None else None
            _orig_post = getattr(_qm, "process_weights_after_loading", None) if _qm is not None else None
            if _orig_post is None or getattr(_orig_post, "_q4_gdn_merged", False):
                continue

            @wraps(_orig_post)
            def _q4_gdn_proj_post(*args, __orig=_orig_post, __layer=layer, **kwargs):
                _res = __orig(*args, **kwargs)
                _install_merged_gdn_proj(__layer)
                return _res

            try:
                _q4_gdn_proj_post._q4_gdn_merged = True
            except Exception:
                pass
            _qm.process_weights_after_loading = _q4_gdn_proj_post


def _normalize_causal_cache_indices"""

FWD_OLD = """            if not self.gqa_interleaved_layout:
                mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                num_tokens = mixed_qkvz.size(0)
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                z = z.reshape(z.size(0), -1, self.head_v_dim)
                ba, _ = self.in_proj_ba(hidden_states)
                b, a = self._split_ba_for_tp(ba)
"""
FWD_NEW = """            if not self.gqa_interleaved_layout:
                # [gdn-merged-proj] one GEMV for in_proj_qkvz + in_proj_ba
                _merged_w = getattr(self, "_q4_merged_proj_weight", None)
                if _merged_w is not None:
                    _merged_out = nn.functional.linear(hidden_states, _merged_w)
                    mixed_qkvz, ba = _merged_out.split(
                        [self._q4_merged_qkvz_rows, self._q4_merged_ba_rows], dim=-1
                    )
                    num_tokens = mixed_qkvz.size(0)
                else:
                    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                    num_tokens = mixed_qkvz.size(0)
                    ba, _ = self.in_proj_ba(hidden_states)
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                z = z.reshape(z.size(0), -1, self.head_v_dim)
                b, a = self._split_ba_for_tp(ba)
"""


def _patched(src):
    return MARK in src and "_install_merged_gdn_proj" in src and FWD_NEW in src


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[gdn-merged-proj] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[gdn-merged-proj] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[gdn-merged-proj] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[gdn-merged-proj] already applied")
        return status()
    for name, anchor in [("import", IMPORT_OLD), ("conv", CONV_OLD), ("helper", HELPER_ANCHOR),
                         ("hook", HOOK_ANCHOR), ("fwd", FWD_OLD)]:
        if anchor not in src:
            print("[gdn-merged-proj] ANCHOR MISSING %s" % name)
            return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(IMPORT_OLD, IMPORT_NEW, 1).replace(CONV_OLD, CONV_NEW, 1)
    out = out.replace(HELPER_ANCHOR, HELPER + HELPER_ANCHOR, 1)
    out = out.replace(HOOK_ANCHOR, HOOK_NEW, 1)
    out = out.replace(FWD_OLD, FWD_NEW, 1)
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[gdn-merged-proj] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[gdn-merged-proj] gdn.py: merged in_proj_qkvz+in_proj_ba GEMV (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if _patched(src):
        out = src.replace(IMPORT_NEW, IMPORT_OLD, 1).replace(CONV_NEW, CONV_OLD, 1)
        out = out.replace(HELPER, "", 1).replace(HOOK_NEW, HOOK_ANCHOR, 1).replace(FWD_NEW, FWD_OLD, 1)
        if _syntax_ok(out)[0]:
            open(FILE, "w").write(out)
            return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[gdn-merged-proj] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
