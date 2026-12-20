#!/usr/bin/env python3
"""opt2-genopt G5b: greedy-only sampling fast path (2-launch verify, skip resample).

Supersedes G5 Plan A (which only swapped `_categorical_finalize_kernel` for a tiny kernel; 4 launches,
device -113us but host unchanged -> E2E neutral on host-bound 110, rolled back 2026-12-20 02:52).
Plan B removes the whole `resample()` call for all-greedy batches:
  baseline per step: `_compute_local_logits_stats_kernel` + `_probabilistic_rejection_kernel`
                     + `_resample_kernel` + `_categorical_finalize_kernel` = 4 Triton launches,
                     ~13 tensor allocs (108 host enqueue ~654us/call).
  Plan B:            stats + rejection = 2 Triton launches, 6 allocs; bonus argmax + num_sampled in
                     the rejection kernel using the bonus-row block stats (computed by the stats
                     kernel for greedy bonus rows). Host ~-300us + device ~-0.11ms (est).
  Non-greedy / synthetic / block-verify / watermark batches keep the original 4-launch path exactly.

Patches (idempotent, AST-checked, env-gated `Q4_GREEDY_FINALIZE=1` default 0 inert, byte-identical revert):
  1) vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
       `_compute_local_logits_stats_kernel`: + `COMPUTE_BONUS_GREEDY: tl.constexpr`; for greedy bonus
       rows compute target local max/argmax (non-greedy bonus rows still early-return);
       call site passes `COMPUTE_BONUS_GREEDY=False`.
  2) vllm-ascend/vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py
       `_probabilistic_rejection_kernel`: + `GREEDY_FAST: tl.constexpr`; when temp==0: bonus row
       argmax from target_local_max/argmax, store sampled[rejected_step], store rejected_step+1;
       `rejection_sample(..., greedy_only=False)`; q4_greedy_fast gate; reuse fp32 scratch for
       unused sumexp/draft stats; dummy draft_logits reuse target_logits; pass constexpr flags;
       `if q4_greedy_fast: return sampled, num_sampled` before resample().
  3) vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py
       `_verify`: pass `greedy_only=bool(np.all(self.sampler.sampling_states.temperature.np[idx_mapping_np] == 0.0))`.
Usage: python3 apply_greedy_finalize.py [--apply|--revert|--status|--check]
"""
import ast, os, shutil, sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
F1 = os.path.join(WS, "vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py")
F2 = os.path.join(WS, "vllm-ascend/vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py")
F3 = os.path.join(WS, "vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py")
ENV_NAME = "Q4_GREEDY_FINALIZE"

UP_SIG_OLD = "    BLOCK_SIZE: tl.constexpr,\n    HAS_DRAFT_LOGITS: tl.constexpr,\n):\n"
UP_SIG_NEW = "    BLOCK_SIZE: tl.constexpr,\n    HAS_DRAFT_LOGITS: tl.constexpr,\n    COMPUTE_BONUS_GREEDY: tl.constexpr,\n):\n"
UP_BONUS_OLD = ("    if _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):\n"
                "        # Max/argmax and summed exponentials are not needed.\n"
                "        return\n")
UP_BONUS_NEW = ("    if COMPUTE_BONUS_GREEDY:\n"
                "        _q4_is_bonus = _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits)\n"
                "        _q4_rs_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)\n"
                "        _q4_temp = tl.load(temp_ptr + _q4_rs_idx).to(tl.float32)\n"
                "        _q4_skip = _q4_is_bonus & (_q4_temp != 0.0)\n"
                "    else:\n"
                "        _q4_skip = _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits)\n"
                "    if _q4_skip:\n"
                "        # Max/argmax and summed exponentials are not needed.\n"
                "        return\n")
UP_CALL_OLD = ("        BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n"
               "        HAS_DRAFT_LOGITS=has_draft_logits,\n"
               "    )\n\n    # Precompute the running joint ratio")
UP_CALL_NEW = ("        BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n"
               "        HAS_DRAFT_LOGITS=has_draft_logits,\n"
               "        COMPUTE_BONUS_GREEDY=False,\n"
               "    )\n\n    # Precompute the running joint ratio")

RSU_SIG_OLD = "    POSTERIOR_THRESHOLD: tl.constexpr,\n    POSTERIOR_ALPHA: tl.constexpr,\n):\n"
RSU_SIG_NEW = "    POSTERIOR_THRESHOLD: tl.constexpr,\n    POSTERIOR_ALPHA: tl.constexpr,\n    GREEDY_FAST: tl.constexpr,\n):\n"
RSU_STORE_OLD = "    tl.store(rejected_steps_ptr + req_idx, rejected_step)\n"
RSU_STORE_NEW = '''    if GREEDY_FAST:
        if temp == 0.0:
            # [greedy-finalize] bonus token argmax + num_sampled finalize in place
            _q4_is_bonus = rejected_step == (num_tokens - 1)
            _q4_blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
            _q4_mask = (_q4_blocks < vocab_num_blocks) & _q4_is_bonus
            _q4_row = start_idx + rejected_step
            _q4_lmax = tl.load(
                target_local_max_ptr + _q4_row * target_local_max_stride + _q4_blocks,
                mask=_q4_mask,
                other=float("-inf"),
            )
            _q4_lmax = tl.where(_q4_lmax != _q4_lmax, float("-inf"), _q4_lmax)
            _q4_sel = tl.argmax(_q4_lmax, axis=0)
            _q4_tok = tl.load(
                target_local_argmax_ptr + _q4_row * target_local_argmax_stride + _q4_sel,
                mask=_q4_is_bonus,
                other=0,
            )
            tl.store(
                sampled_ptr + req_idx * sampled_stride + rejected_step,
                _q4_tok,
                mask=_q4_is_bonus,
            )
            tl.store(rejected_steps_ptr + req_idx, rejected_step + 1)
        else:
            tl.store(rejected_steps_ptr + req_idx, rejected_step)
    else:
        tl.store(rejected_steps_ptr + req_idx, rejected_step)
'''
RSU_DEFSIG_OLD = "    skip_masked_vocab_blocks: bool = False,\n) -> tuple[torch.Tensor, torch.Tensor]:\n"
RSU_DEFSIG_NEW = "    skip_masked_vocab_blocks: bool = False,\n    greedy_only: bool = False,\n) -> tuple[torch.Tensor, torch.Tensor]:\n"
RSU_FAST_OLD = ("    if use_fp64:\n"
                "        raise NotImplementedError(\"FP64 rejection sampling is not supported on NPU.\")\n"
                "    # Upstream passes a `DraftLogitsCache` (values plus an optional per-row\n")
RSU_FAST_NEW = ("    if use_fp64:\n"
                "        raise NotImplementedError(\"FP64 rejection sampling is not supported on NPU.\")\n"
                "    # [greedy-finalize] all-greedy batch: skip resample(), finalize in rejection kernel\n"
                "    q4_greedy_fast = (\n"
                "        greedy_only\n"
                "        and _Q4_GREEDY_FINALIZE\n"
                "        and synthetic_conditional_rates is None\n"
                "        and not use_block_verification\n"
                "    )\n"
                "    # Upstream passes a `DraftLogitsCache` (values plus an optional per-row\n")
RSU_DUMMY_OLD = "        draft_logits = target_logits.new_empty(1, 1, 1)\n"
RSU_DUMMY_NEW = "        draft_logits = target_logits if q4_greedy_fast else target_logits.new_empty(1, 1, 1)\n"
RSU_ALLOC_OLD = ("    target_local_sumexp = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)\n"
                 "    draft_local_max = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)\n"
                 "    draft_local_sumexp = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)\n")
RSU_ALLOC_NEW = (RSU_ALLOC_OLD +
                 "    if q4_greedy_fast:\n"
                 "        # [greedy-finalize] greedy path never reads sumexp / draft stats: reuse fp32 scratch\n"
                 "        target_local_sumexp = target_local_max\n"
                 "        draft_local_max = target_local_max\n"
                 "        draft_local_sumexp = target_local_max\n")
RSU_STATSCALL_OLD = ("        HAS_DRAFT_LOGITS=has_draft_logits,\n"
                     "        # TODO: Remove this workaround after the Triton Ascend AutoBlockify\n")
RSU_STATSCALL_NEW = ("        HAS_DRAFT_LOGITS=has_draft_logits,\n"
                     "        COMPUTE_BONUS_GREEDY=q4_greedy_fast,\n"
                     "        # TODO: Remove this workaround after the Triton Ascend AutoBlockify\n")
RSU_REJCALL_OLD = ("        POSTERIOR_THRESHOLD=posterior_threshold if use_entropy_verify else 1.0,\n"
                   "        POSTERIOR_ALPHA=posterior_alpha if use_entropy_verify else 0.0,\n"
                   "        num_warps=1,\n"
                   "    )\n")
RSU_REJCALL_NEW = ("        POSTERIOR_THRESHOLD=posterior_threshold if use_entropy_verify else 1.0,\n"
                   "        POSTERIOR_ALPHA=posterior_alpha if use_entropy_verify else 0.0,\n"
                   "        GREEDY_FAST=q4_greedy_fast,\n"
                   "        num_warps=1,\n"
                   "    )\n")
RSU_RESAMPLE_OLD = "    # Resample the rejected/bonus tokens.\n    resample(\n"
RSU_RESAMPLE_NEW = ("    if q4_greedy_fast:\n"
                    "        return sampled, num_sampled\n\n"
                    "    # Resample the rejected/bonus tokens.\n    resample(\n")

RS_OLD = "            use_fp64=self.sampler.use_fp64_gumbel,\n"
RS_NEW = ("            use_fp64=self.sampler.use_fp64_gumbel,\n"
          "            greedy_only=bool(np.all(self.sampler.sampling_states.temperature.np[idx_mapping_np] == 0.0)),\n")

def _read(f):
    return open(f, "rb").read().decode("utf-8")

def _write_like(f, text):
    raw = open(f, "rb").read()
    if b"\r\n" in raw:
        open(f, "wb").write(text.replace("\n", "\r\n").encode("utf-8"))
    else:
        open(f, "wb").write(text.encode("utf-8"))

def _backup(f, bak):
    if not os.path.exists(bak):
        shutil.copyfile(f, bak)

def _rep(s, old, new, name):
    assert s.count(old) == 1, "%s anchor count=%d" % (name, s.count(old))
    return s.replace(old, new, 1)

def check():
    for f in (F1, F2, F3):
        if not os.path.isfile(f):
            return False, "MISSING " + f
        try:
            ast.parse(_read(f))
        except SyntaxError as e:
            return False, "%s syntax %s:%s" % (os.path.basename(f), e.lineno, e.msg)
    s1, s2, s3 = _read(F1), _read(F2), _read(F3)
    c1 = ("COMPUTE_BONUS_GREEDY: tl.constexpr" in s1 and "COMPUTE_BONUS_GREEDY=False" in s1
          and "_q4_is_bonus = _is_bonus_logit" in s1)
    c2 = ("GREEDY_FAST: tl.constexpr" in s2 and "q4_greedy_fast = (" in s2
          and "if q4_greedy_fast:\n        return sampled, num_sampled" in s2
          and "greedy_only: bool = False" in s2 and "_Q4_GREEDY_FINALIZE" in s2
          and "GREEDY_FAST=q4_greedy_fast" in s2 and "COMPUTE_BONUS_GREEDY=q4_greedy_fast" in s2)
    c3 = "greedy_only=bool(np.all(self.sampler.sampling_states.temperature.np[idx_mapping_np] == 0.0))" in s3
    ok = c1 and c2 and c3
    return ok, "f1=%s f2=%s f3=%s" % (c1, c2, c3)

def status():
    ok, msg = check()
    print("[gfinal] %s (env %s=%s)" % (msg, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    print("[gfinal] status: patched=%s (env %s=%s)" % (ok, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    return 0 if ok else 1

def apply():
    ok, msg = check()
    if ok:
        print("[gfinal] already patched")
        return status()
    if msg and "syntax" in msg or msg.startswith("MISSING"):
        print("[gfinal] REFUSE %s" % msg)
        return 4
    orig = {f: _read(f) for f in (F1, F2, F3)}
    # F1
    s = orig[F1]
    if "COMPUTE_BONUS_GREEDY: tl.constexpr" not in s:
        s = _rep(s, UP_SIG_OLD, UP_SIG_NEW, "up_sig")
        s = _rep(s, UP_BONUS_OLD, UP_BONUS_NEW, "up_bonus")
        s = _rep(s, UP_CALL_OLD, UP_CALL_NEW, "up_call")
        ast.parse(s)
        _backup(F1, F1 + ".orig_gfinal")
        _write_like(F1, s)
        print("[gfinal] patched upstream rejection_sampler_utils.py (stats bonus row)")
    # F2
    s = orig[F2]
    if "GREEDY_FAST: tl.constexpr" not in s:
        if "import os\n" not in s:
            s = _rep(s, "from typing import Any, cast\n", "from typing import Any, cast\nimport os\n", "rsu_os")
        s = _rep(s, "_ENTROPY_EPSILON = 1e-10\n",
                 "_ENTROPY_EPSILON = 1e-10\n_Q4_GREEDY_FINALIZE = os.environ.get(\"Q4_GREEDY_FINALIZE\", \"0\") == \"1\"  # [greedy-finalize]\n",
                 "rsu_env")
        s = _rep(s, RSU_SIG_OLD, RSU_SIG_NEW, "rsu_sig")
        s = _rep(s, RSU_STORE_OLD, RSU_STORE_NEW, "rsu_store")
        s = _rep(s, RSU_DEFSIG_OLD, RSU_DEFSIG_NEW, "rsu_defsig")
        s = _rep(s, RSU_FAST_OLD, RSU_FAST_NEW, "rsu_fast")
        s = _rep(s, RSU_DUMMY_OLD, RSU_DUMMY_NEW, "rsu_dummy")
        s = _rep(s, RSU_ALLOC_OLD, RSU_ALLOC_NEW, "rsu_alloc")
        s = _rep(s, RSU_STATSCALL_OLD, RSU_STATSCALL_NEW, "rsu_statscall")
        s = _rep(s, RSU_REJCALL_OLD, RSU_REJCALL_NEW, "rsu_rejcall")
        s = _rep(s, RSU_RESAMPLE_OLD, RSU_RESAMPLE_NEW, "rsu_resample")
        ast.parse(s)
        _backup(F2, F2 + ".orig_gfinal")
        _write_like(F2, s)
        print("[gfinal] patched Ascend rejection_sampler_utils.py (2-launch greedy path)")
    # F3
    s = orig[F3]
    if RS_NEW not in s:
        s = _rep(s, RS_OLD, RS_NEW, "rs_verify")
        ast.parse(s)
        _backup(F3, F3 + ".orig_gfinal")
        _write_like(F3, s)
        print("[gfinal] patched rejection_sampler.py (_verify greedy_only)")
    return status()

def revert():
    n = 0
    for f in (F3, F2, F1):
        bak = f + ".orig_gfinal"
        if os.path.exists(bak):
            shutil.copyfile(bak, f); n += 1
            print("[gfinal] restored %s" % os.path.basename(f))
    return n

if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[gfinal] reverted %d file(s)" % revert()); sys.exit(0)
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
