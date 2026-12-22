#!/usr/bin/env python3
"""C9: fuse `_prepare_ngram_context` small-op chain into one Triton kernel.

C6 re-profile (109) shows `_prepare_ngram_context` costs ~1.38ms/step
(profiled, 2 calls/step, ~0.69ms/call) and worker main-thread CPU
(25.4-27.2ms/step) is now the bottleneck (> decode step 22.3-24.0ms).
The upstream Qwen4 amd implementation does ~10 small NPU ops per call:

  context.fill_(eos)
  request_indices = idx_mapping[:num_reqs].long()
  context_end = num_computed_tokens[request_indices].long()
  token_indices = context_end.unsqueeze(1) + offsets
  valid = token_indices >= 0; token_indices.clamp_min_(0)
  context_tokens = all_token_ids[request_indices[:,None], token_indices]
  context[:num_reqs].copy_(where(valid, context_tokens, eos))

This patch adds an env-gated (`Q4_FAST_NGRAM=1`) fast path in the Ascend
model-state override that launches one triton kernel over `max_reqs` rows:
for each request row i < num_reqs it reads idx_mapping[i] and
num_computed_tokens[req], then for j in [0, L) copies
all_token_ids[req, max(ce-L+j, 0)] (or eos if negative) into
ngram_context[i, j]; rows >= num_reqs are filled with eos.  L = ngram_size-1
(=2) is a constexpr.  PCP/dummy/unsupported-device paths fall back to the
upstream implementation.

Usage: python3 apply_ngram_fast.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "model_state.py")
BAK = ".orig_ngramfast"
MARK = "[q4-ngram-fast]"
OLD_MARK = "[ngram-fast]"

OLD_HEAD = """    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is None or getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
"""

NEW_HEAD = """    def _prepare_ngram_context(self, input_batch, req_states):
        # [q4-ngram-fast] fused triton path for the common single-rank decode case
        if (
            os.environ.get("Q4_FAST_NGRAM", "0") == "1"
            and getattr(self, "uses_ngram_embedding", False)
            and input_batch.pcp is None
            and not getattr(input_batch, "is_dummy", False)
        ):
            fast = _q4_ngram_context_fast(self, input_batch, req_states)
            if fast is not None:
                return fast
        if input_batch.pcp is None or getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
"""

IMPORT_ANCHOR = "from __future__ import annotations\n\nfrom typing import Any\n"
IMPORT_NEW = "from __future__ import annotations\n\nimport os  # [q4-ngram-fast]\nfrom typing import Any\n"

APPENDIX = """

# [q4-ngram-fast] begin
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_ngram_ctx_kernel(
        ctx_ptr,
        ids_ptr,
        idx_ptr,
        ncomp_ptr,
        eos,
        n_reqs,
        L: tl.constexpr,
        stride_ids_req,
        stride_ids_tok,
        stride_idx,
        stride_ncomp,
    ):
        pid = tl.program_id(0)
        if pid < n_reqs:
            req = tl.load(idx_ptr + pid * stride_idx).to(tl.int64)
            ce = tl.load(ncomp_ptr + req * stride_ncomp).to(tl.int64)
            for j in tl.static_range(L):
                t = ce - L + j
                if t >= 0:
                    val = tl.load(ids_ptr + req * stride_ids_req + t * stride_ids_tok)
                else:
                    val = eos
                tl.store(ctx_ptr + pid * L + j, val)
        else:
            for j in tl.static_range(L):
                tl.store(ctx_ptr + pid * L + j, eos)
except Exception:  # pragma: no cover
    _q4_ngram_ctx_kernel = None


def _q4_ngram_context_fast(state, input_batch, req_states):
    if _q4_ngram_ctx_kernel is None:
        return None
    try:
        ctx = state.ngram_context
        if ctx is None or ctx.dtype != torch.int32 or ctx.dim() != 2 or ctx.stride(1) != 1:
            return None
        max_reqs = int(ctx.shape[0])
        L = int(ctx.shape[1])
        if L <= 0 or L > 8:
            return None
        num_reqs = int(input_batch.num_reqs)
        if num_reqs < 0 or num_reqs > max_reqs:
            return None
        idx_mapping = input_batch.idx_mapping
        ncomp = req_states.num_computed_tokens.gpu
        all_ids = req_states.all_token_ids.gpu
        if idx_mapping is None or ncomp is None or all_ids is None:
            return None
        if idx_mapping.numel() < num_reqs or int(idx_mapping.stride(-1)) != 1:
            return None
        if (
            idx_mapping.device.type != "npu"
            or ncomp.device.type != "npu"
            or all_ids.device.type != "npu"
        ):
            if not getattr(state, "_q4_ngram_fast_warned", False):
                state._q4_ngram_fast_warned = True
                print(
                    "[q4-ngram-fast] fallback: devices idx=%s ncomp=%s ids=%s"
                    % (idx_mapping.device, ncomp.device, all_ids.device),
                    flush=True,
                )
            return None
        if all_ids.dim() != 2 or int(all_ids.stride(1)) != 1 or int(ncomp.dim()) != 1:
            return None
        if int(all_ids.shape[0]) < 1:
            return None
        _q4_ngram_ctx_kernel[(max_reqs,)](
            ctx,
            all_ids,
            idx_mapping,
            ncomp,
            int(state.ngram_eos_token_id),
            num_reqs,
            L=L,
            stride_ids_req=int(all_ids.stride(0)),
            stride_ids_tok=int(all_ids.stride(1)),
            stride_idx=int(idx_mapping.stride(0)),
            stride_ncomp=int(ncomp.stride(0)),
        )
        return ctx
    except Exception as exc:  # pragma: no cover
        if not getattr(state, "_q4_ngram_fast_warned", False):
            state._q4_ngram_fast_warned = True
            print("[q4-ngram-fast] fallback: %s: %s" % (type(exc).__name__, exc), flush=True)
        return None
# [q4-ngram-fast] end
"""


OLD_NEW_HEAD = NEW_HEAD.replace("[q4-ngram-fast]", OLD_MARK)  # 兼容旧机：旧 tag 已打补丁态


def _patched(src):
    return (
        (MARK in src or OLD_MARK in src)
        and (NEW_HEAD in src or OLD_NEW_HEAD in src)
        and "_q4_ngram_ctx_kernel" in src
    )


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[q4-ngram-fast] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    _tag = MARK if MARK in src else (OLD_MARK if OLD_MARK in src else "-")
    print("[q4-ngram-fast] status: patched=%s tag=%s syntax_ok=%s %s" % (_patched(src), _tag, ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[q4-ngram-fast] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        if OLD_MARK in src:
            out = src.replace(OLD_MARK, MARK)
            ok, err = _syntax_ok(out)
            if not ok or not _patched(out):
                print("[q4-ngram-fast] REFUSE tag-sync: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
                return 4
            if not os.path.exists(FILE + BAK):
                open(FILE + BAK, "w").write(src)
            open(FILE, "w").write(out)
            print("[q4-ngram-fast] tag synced (legacy [ngram-fast] -> [q4-ngram-fast]; no behavior change)")
            return status()
        print("[q4-ngram-fast] already applied")
        return status()
    if OLD_HEAD not in src:
        print("[q4-ngram-fast] ANCHOR MISSING (_prepare_ngram_context head)")
        return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(OLD_HEAD, NEW_HEAD, 1)
    if "import os  # [q4-ngram-fast]" not in out:
        if IMPORT_ANCHOR not in out:
            print("[q4-ngram-fast] IMPORT ANCHOR MISSING")
            return 3
        out = out.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    if not out.endswith("\n"):
        out += "\n"
    out += APPENDIX
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[q4-ngram-fast] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[q4-ngram-fast] model_state.py: fused triton ngram-context prepare (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    changed = 0
    for _head in (NEW_HEAD, OLD_NEW_HEAD):
        if _head in src:
            src = src.replace(_head, OLD_HEAD, 1)
            changed = 1
            break
    for _tag in (MARK, OLD_MARK):
        idx = src.find("\n# %s begin" % _tag)
        if idx >= 0:
            end = src.find("# %s end" % _tag, idx)
            if end >= 0:
                src = src[:idx] + src[end + len("# %s end" % _tag):]
                changed = 1
                break
    for _imp in ("import os  # %s\n" % MARK, "import os  # %s\n" % OLD_MARK):
        if _imp in src:
            src = src.replace(_imp, "", 1)
            changed = 1
            break
    if changed:
        src = src.rstrip("\n") + "\n"
        open(FILE, "w").write(src)
        return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[q4-ngram-fast] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
