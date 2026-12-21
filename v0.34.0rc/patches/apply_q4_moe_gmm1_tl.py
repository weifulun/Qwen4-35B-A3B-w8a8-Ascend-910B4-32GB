#!/usr/bin/env python3
"""Round-10 M5: W8A8 GMM1 -> grouped_matmul_swiglu_quant_weight_nz_tensor_list with per-expert W13 lists.

env Q4_MOE_GMM1_TENSOR_LIST=1 (default 0 -> byte-identical old path).
- w8a8_dynamic.py: at process_weights_after_loading, when env on & not EPLB, build
  layer._q4_w13_tl_list (per-expert NZ clones of w13) + layer._q4_w13_tl_scale_list
  (fp32 per-expert scales), set layer._q4_gmm1_tl_on=True, delete single w13 tensors
  (same total bytes; w2/w2_scale stay single-tensor -> GMM2 path unchanged).
- _get_mlp_weights: hybrid return (w13 lists, w2 single-element lists).
- apply_gmm1_act_quant: treat _q4_gmm1_tl_on as tensor_list-enabled in
  _custom_gmm_swiglu_enabled(...) -> existing tensor_list branch (no new op).
Runtime requirements: vendor op_proto must contain InferShape for
GroupedMatmulSwigluQuantWeightNzTensorList (libtl_proto.so built from
proto_tl/tl_infershape.cpp; staged into deploy + vendor op_proto path).
Runs inside opaque custom-op Python (_forward_impl/apply_moe_mlp) -> no Dynamo
traced reader of mutable attrs (unlike M1); still gate with compile-boundary smoke.
Usage: --apply | --revert | --status | --check ; env Q4_WS override workspace (default /vllm-workspace).
"""
import ast, os, sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
F = os.path.join(WS, "vllm-ascend", "vllm_ascend", "quantization", "methods", "w8a8", "w8a8_dynamic.py")
MARK = "[q4-gmm1-tl]"
BASE_SHA = "42979665d387b0c73a402cbc4c8b14c308a750bd55c7ea26381efc263aa96110"
LIB_SRC = os.environ.get("Q4_GMM1_TL_LIB", "/workspace/deploy/libtl_proto.so")
VENDOR_PROTO_DIR = os.path.join(WS, "vllm-ascend", "vllm_ascend", "_cann_ops_custom", "vendors",
                                "custom_transformer", "op_proto", "lib", "linux", "aarch64")
LIB_DST = os.path.join(VENDOR_PROTO_DIR, "libtl_proto.so")

E1_OLD = "from typing import Any\n\nimport torch\n"
E1_NEW = "import os  # [q4-gmm1-tl]\nfrom typing import Any\n\nimport torch\n"

E2_OLD = '''        if self.use_expert_weight_list:
            layer.w13_weight_list = [weight.clone() for weight in layer.w13_weight.data.unbind(dim=0)]
'''
E2_NEW = '''        if (not self.use_expert_weight_list) and os.environ.get("Q4_MOE_GMM1_TENSOR_LIST", "0") == "1":
            # [q4-gmm1-tl] per-expert W13 list for grouped_matmul_swiglu_quant_weight_nz_tensor_list;
            # w2 / w2_weight_scale stay single-tensor so GMM2 path is unchanged.
            layer._q4_w13_tl_list = [weight.clone() for weight in layer.w13_weight.data.unbind(dim=0)]
            layer._q4_w13_tl_scale_list = [
                scale.clone() for scale in layer.w13_weight_scale_fp32.data.unbind(dim=0)
            ]
            layer._q4_gmm1_tl_on = True
            del layer.w13_weight
            del layer.w13_weight_scale_fp32
            torch.npu.empty_cache()
        if self.use_expert_weight_list:
            layer.w13_weight_list = [weight.clone() for weight in layer.w13_weight.data.unbind(dim=0)]
'''

E3_OLD = '''    def _get_mlp_weights(self, layer: torch.nn.Module) -> tuple:
        """Return (w1, w1_scale, w2, w2_scale) in the standard MLP layout."""
        if self.use_expert_weight_list:
            return (
                layer.w13_weight_list,
                layer.w13_weight_scale_fp32_list,
                layer.w2_weight_list,
                layer.w2_weight_scale_list,
            )
        return (
            [layer.w13_weight],
            [layer.w13_weight_scale_fp32],
            [layer.w2_weight],
            [layer.w2_weight_scale],
        )
'''
E3_NEW = '''    def _get_mlp_weights(self, layer: torch.nn.Module) -> tuple:
        """Return (w1, w1_scale, w2, w2_scale) in the standard MLP layout."""
        if self.use_expert_weight_list:
            return (
                layer.w13_weight_list,
                layer.w13_weight_scale_fp32_list,
                layer.w2_weight_list,
                layer.w2_weight_scale_list,
            )
        if getattr(layer, "_q4_gmm1_tl_on", False):
            # [q4-gmm1-tl] GMM1 uses per-expert lists; GMM2 keeps single-tensor layout
            return (
                layer._q4_w13_tl_list,
                layer._q4_w13_tl_scale_list,
                [layer.w2_weight],
                [layer.w2_weight_scale],
            )
        return (
            [layer.w13_weight],
            [layer.w13_weight_scale_fp32],
            [layer.w2_weight],
            [layer.w2_weight_scale],
        )
'''

E4_OLD = "        if _custom_gmm_swiglu_enabled(fusion, self.use_expert_weight_list, activation):\n"
E4_NEW = "        if _custom_gmm_swiglu_enabled(fusion, self.use_expert_weight_list or getattr(layer, \"_q4_gmm1_tl_on\", False), activation):  # [q4-gmm1-tl]\n"

EDITS = (("E1", E1_OLD, E1_NEW), ("E2", E2_OLD, E2_NEW), ("E3", E3_OLD, E3_NEW), ("E4", E4_OLD, E4_NEW))

def _read():
    return open(F, "r", encoding="utf-8").read()

def _syntax(text):
    try:
        ast.parse(text); return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)

def _patched(s):
    return MARK in s and "_q4_gmm1_tl_on" in s and "_q4_w13_tl_list" in s and "_q4_w13_tl_scale_list" in s

def status():
    s = _read()
    p = _patched(s)
    ok, err = _syntax(s)
    import hashlib
    lib_sha = hashlib.sha256(open(LIB_DST, "rb").read()).hexdigest()[:16] if os.path.isfile(LIB_DST) else "none"
    print("[q4-gmm1-tl] status: patched=%s syntax_ok=%s lib=%s env=%s" % (
        p, ok, lib_sha, os.environ.get("Q4_MOE_GMM1_TENSOR_LIST", "0")))
    return 0 if (p and ok and lib_sha != "none") else 1

def apply():
    s = _read()
    if _patched(s):
        print("[q4-gmm1-tl] already applied"); return status()
    out = s
    for name, old, new in EDITS:
        if old not in out:
            print("[q4-gmm1-tl] REFUSE: anchor %s not found (expects w8a8_dynamic base %s)" % (name, BASE_SHA[:16]))
            return 3
        if out.count(old) != 1:
            print("[q4-gmm1-tl] REFUSE: anchor %s not unique (%d)" % (name, out.count(old)))
            return 3
        out = out.replace(old, new, 1)
    ok, err = _syntax(out)
    if not ok:
        print("[q4-gmm1-tl] REFUSE syntax: %s" % err); return 4
    b = F + ".orig_q4gmm1tl"
    if not os.path.isfile(b):
        open(b, "w", encoding="utf-8").write(s)
    open(F, "w", encoding="utf-8").write(out)
    if not _patched(_read()):
        print("[q4-gmm1-tl] REFUSE verification failed"); return 4
    # install inferShape proto lib into vendor op_proto dir (no env change needed; loaded with vendor)
    if os.path.isfile(LIB_SRC):
        os.makedirs(VENDOR_PROTO_DIR, exist_ok=True)
        if os.path.isfile(LIB_DST) and not os.path.isfile(LIB_DST + ".orig_q4gmm1tl"):
            import shutil
            shutil.copy2(LIB_DST, LIB_DST + ".orig_q4gmm1tl")
        import shutil
        shutil.copy2(LIB_SRC, LIB_DST)
        print("[q4-gmm1-tl] installed %s -> %s" % (LIB_SRC, LIB_DST))
    else:
        print("[q4-gmm1-tl] WARNING: lib asset %s missing; tensor_list op will fail inferShape until installed" % LIB_SRC)
    print("[q4-gmm1-tl] w8a8_dynamic.py patched (AST ok); env Q4_MOE_GMM1_TENSOR_LIST=1")
    return status()

def revert():
    s = _read()
    if not _patched(s):
        print("[q4-gmm1-tl] not applied"); return status()
    out = s
    for name, old, new in reversed(EDITS):
        if new not in out:
            print("[q4-gmm1-tl] REFUSE revert: %s not found" % name); return 4
        out = out.replace(new, old, 1)
    ok, err = _syntax(out)
    if not ok:
        print("[q4-gmm1-tl] REFUSE revert syntax: %s" % err); return 4
    if _patched(out):
        print("[q4-gmm1-tl] REFUSE revert: markers remain"); return 4
    open(F, "w", encoding="utf-8").write(out)
    # restore/remove inferShape proto lib
    if os.path.isfile(LIB_DST + ".orig_q4gmm1tl"):
        import shutil
        shutil.copy2(LIB_DST + ".orig_q4gmm1tl", LIB_DST)
        os.remove(LIB_DST + ".orig_q4gmm1tl")
        print("[q4-gmm1-tl] restored original vendor proto lib")
    elif os.path.isfile(LIB_DST):
        os.remove(LIB_DST)
        print("[q4-gmm1-tl] removed installed libtl_proto.so")
    print("[q4-gmm1-tl] reverted (byte-identical to backup)")
    return status()

def check():
    s = _read()
    print("[q4-gmm1-tl] check: anchors=%s patched=%s lib_src=%s vendor_dir=%s" % (
        all(old in s for _, old, _ in EDITS), _patched(s), os.path.isfile(LIB_SRC), os.path.isdir(VENDOR_PROTO_DIR)))
    return 0

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "--status"
    if cmd == "--apply": sys.exit(apply())
    elif cmd == "--revert": sys.exit(revert())
    elif cmd == "--status": sys.exit(status())
    elif cmd == "--check": sys.exit(check())
    else: print("usage: --apply|--revert|--status|--check"); sys.exit(2)
