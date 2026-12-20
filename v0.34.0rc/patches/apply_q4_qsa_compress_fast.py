#!/usr/bin/env python3
"""QSA compress+norm+MRoPE+store fast kernel (env Q4_QSA_COMPRESS_FAST=1).

Finding (108 read-only ablation, compress_mb.py, 109 same ops/triton/qwen4_exp/qsa.py sha b2897da4):
  - current fused `_compress_qsa_groups_kernel` rows=6: graph 15.43us/call (trace 17.9us);
    pooling-only (FUSE_NORM_STORE=False): 2.69us; removing `tl.gather(position_values, axis)`:
    4.11us; removing partner gather: no change (16.12us) -> the 4-wide position vector gather
    with a 128-wide axis index is the ~11us hot spot (slow Triton-Ascend lowering).
  - fast rewrite: scalar per-axis position loads (raw/state) + mask select for cos/sin rows +
    extract_slice/insert_slice for the 64-dim partial MRoPE (same scheme as
    qsa_rmsnorm_mrope) -> graph **4.48us/call** (3.4x); bit-exact vs original on written cache
    slots (maxdiff 0.0, rows=6 direct kernel, all num_warps/int32 variants).
  - gated to fused path only (fuse_norm_store & load_rope_positions & head_dim 128 &
    rotary_dim 64 & mrope_section(11,10)); other paths keep the original kernel.

Patch (idempotent, env gated):
  1. vllm_ascend/ops/triton/qwen4_exp/qsa.py: import os; wrapper dispatch (_q4_compress_kernel
     = fast kernel when env+contract hit else original); appendix kernel.
  2. start.sh: apply hook + export Q4_QSA_COMPRESS_FAST=1.
P1b does not touch ops/triton/qwen4_exp/qsa.py.

Usage: python3 apply_q4_qsa_compress_fast.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
QSA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "triton", "qwen4_exp", "qsa.py")
DEP = os.environ.get("Q4_DEPLOY_DIR", "/workspace/deploy")
if not os.path.isdir(DEP):
    DEP = "/data/qwen4-034-deploy"
START = os.path.join(DEP, "start.sh")
BAK = ".orig_q4compressfast"
MARK = "[q4-qsa-compress-fast]"

IMPORT_OLD = '''from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
'''
IMPORT_NEW = '''from __future__ import annotations

import os

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
'''

LAUNCH_OLD = '''    _compress_qsa_groups_kernel[(rows,)](
'''
LAUNCH_NEW = '''    _q4_compress_kernel = _compress_qsa_groups_kernel
    if (
        os.environ.get("Q4_QSA_COMPRESS_FAST", "0") == "1"
        and fuse_norm_store
        and load_rope_positions
        and raw_keys.shape[2] == 128
        and _FUSED_ROPE_DIM == 64
        and tuple(_FUSED_MROPE_SECTIONS) == (11, 11, 10)
        and _compress_qsa_groups_fast_kernel is not None
    ):
        # [q4-qsa-compress-fast] gather-free scalar-position MRoPE path (bit-exact)
        _q4_compress_kernel = _compress_qsa_groups_fast_kernel
    _q4_compress_kernel[(rows,)](
'''

APP_OLD = '''__all__ = [
    "can_fuse_qsa_compress_norm_store",
    "pack_qsa_group_indices_npu",
    "qsa_compress_groups_with_ratio",
    "qsa_store_cache_rows",
]
'''
APP_NEW = APP_OLD + '''
# [q4-qsa-compress-fast] begin
# Gather-free fused compress+norm+MRoPE+store (bit-exact; see module docstring).
try:
    from vllm_ascend.ops.triton.triton_utils import extract_slice as _q4_extract_slice
    from vllm_ascend.ops.triton.triton_utils import insert_slice as _q4_insert_slice

    @triton.jit
    def _compress_qsa_groups_fast_kernel(
        raw_keys_ptr,
        raw_positions_ptr,
        compressor_state_cache_ptr,
        rope_cache_ptr,
        compressor_state_table_ptr,
        token_to_req_ptr,
        query_start_loc_ptr,
        logical_positions_ptr,
        compressed_slots_ptr,
        pooled_ptr,
        first_positions_ptr,
        stride_raw_row,
        stride_raw_dim,
        stride_raw_positions_row,
        stride_raw_positions_dim,
        stride_compressor_state_block,
        stride_compressor_state_token,
        stride_compressor_state_dim,
        stride_rope_block,
        stride_rope_token,
        stride_rope_dim,
        stride_compressor_state_table_req,
        stride_pooled_row,
        stride_pooled_dim,
        stride_positions_row,
        stride_positions_dim,
        num_rows,
        num_compressor_state_blocks,
        num_requests,
        COMPRESSOR_STATE_SIZE: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LOAD_ROPE_POSITIONS: tl.constexpr,
        norm_weight_ptr=None,
        rotary_cache_ptr=None,
        compressed_cache_ptr=None,
        ROTARY_CACHE_ROWS: tl.constexpr = 0,
        ROTARY_CACHE_STRIDE: tl.constexpr = 0,
        COMPRESSED_STRIDE_BLOCK: tl.constexpr = 0,
        COMPRESSED_STRIDE_TOKEN: tl.constexpr = 0,
        COMPRESSED_STRIDE_DIM: tl.constexpr = 0,
        COMPRESSED_PAGE_SIZE: tl.constexpr = 1,
        COMPRESSED_NUM_SLOTS: tl.constexpr = 0,
        NORM_EPS: tl.constexpr = 1e-6,
        FUSE_NORM_STORE: tl.constexpr = False,
        ROTARY_DIM: tl.constexpr = _FUSED_ROPE_DIM,
        MROPE_SECTION_H: tl.constexpr = _FUSED_MROPE_SECTIONS[1],
        MROPE_SECTION_W: tl.constexpr = _FUSED_MROPE_SECTIONS[2],
    ) -> None:
        row = tl.program_id(0)
        dims = tl.arange(0, BLOCK_D)
        request = tl.load(token_to_req_ptr + row)
        end_position = tl.load(logical_positions_ptr + row)
        compressed_slot = tl.load(compressed_slots_ptr + row)
        valid_request = (request >= 0) & (request < num_requests)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        query_row_start = tl.load(query_start_loc_ptr + safe_request, mask=valid_request, other=0)
        query_row_end = tl.load(query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0)
        compressor_state_block = tl.load(
            compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
            mask=valid_request,
            other=-1,
        )
        valid_compressor_state_block = (compressor_state_block >= 0) & (
            compressor_state_block < num_compressor_state_blocks
        )
        valid_row = (
            (row < num_rows)
            & valid_request
            & (row >= query_row_start)
            & (row < query_row_end)
            & (end_position >= COMPRESS_RATIO - 1)
            & (compressed_slot >= 0)
        )
        end_pos32 = end_position.to(tl.int32)
        chunk_start32 = end_pos32 - (row - query_row_start)
        accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for group_offset in tl.static_range(0, COMPRESS_RATIO):
            position = end_pos32 - (COMPRESS_RATIO - 1 - group_offset)
            use_raw = position >= chunk_start32
            raw_row = query_row_start + position - chunk_start32
            raw_values = tl.load(
                raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
                mask=valid_row
                & use_raw
                & (raw_row >= query_row_start)
                & (raw_row < query_row_end)
                & (raw_row < num_rows)
                & (dims < HEAD_DIM),
                other=0.0,
            ).to(tl.float32)
            compressor_state_values = tl.load(
                compressor_state_cache_ptr
                + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_compressor_state_block
                + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                + dims * stride_compressor_state_dim,
                mask=valid_row & ~use_raw & valid_compressor_state_block & (dims < HEAD_DIM),
                other=0.0,
            ).to(tl.float32)
            accumulator += tl.where(use_raw, raw_values, compressor_state_values)
        pooled = (accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(norm_weight_ptr + dims, mask=dims < HEAD_DIM, other=0).to(tl.float32) + 1.0
        variance = tl.sum(pooled * pooled, axis=0) / HEAD_DIM
        normalized = (pooled * tl.rsqrt(variance + NORM_EPS) * weight).to(tl.bfloat16)
        HALF_ROPE: tl.constexpr = ROTARY_DIM // 2
        first_position = end_pos32 - COMPRESS_RATIO + 1
        first_from_raw = first_position >= chunk_start32
        raw_first_row = query_row_start + first_position - chunk_start32
        raw_ok = (
            valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
        )
        state_ok = valid_row & ~first_from_raw & valid_compressor_state_block
        state_base = (
            tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
        )
        p0_raw = tl.load(raw_positions_ptr + raw_first_row * stride_raw_positions_row + 0 * stride_raw_positions_dim, mask=raw_ok, other=0)
        p1_raw = tl.load(raw_positions_ptr + raw_first_row * stride_raw_positions_row + 1 * stride_raw_positions_dim, mask=raw_ok, other=0)
        p2_raw = tl.load(raw_positions_ptr + raw_first_row * stride_raw_positions_row + 2 * stride_raw_positions_dim, mask=raw_ok, other=0)
        p0_st = tl.load(rope_cache_ptr + state_base + 0 * stride_rope_dim, mask=state_ok, other=0)
        p1_st = tl.load(rope_cache_ptr + state_base + 1 * stride_rope_dim, mask=state_ok, other=0)
        p2_st = tl.load(rope_cache_ptr + state_base + 2 * stride_rope_dim, mask=state_ok, other=0)
        p0 = tl.where(valid_row, tl.where(first_from_raw, p0_raw, p0_st), 0)
        p1 = tl.where(valid_row, tl.where(first_from_raw, p1_raw, p1_st), 0)
        p2 = tl.where(valid_row, tl.where(first_from_raw, p2_raw, p2_st), 0)
        p0 = tl.minimum(tl.maximum(p0, 0), ROTARY_CACHE_ROWS - 1)
        p1 = tl.minimum(tl.maximum(p1, 0), ROTARY_CACHE_ROWS - 1)
        p2 = tl.minimum(tl.maximum(p2, 0), ROTARY_CACHE_ROWS - 1)
        off32 = tl.arange(0, HALF_ROPE)
        h_mask = (off32 % 3 == 1) & (off32 < MROPE_SECTION_H * 3)
        w_mask = (off32 % 3 == 2) & (off32 < MROPE_SECTION_W * 3)
        row0 = rotary_cache_ptr + p0.to(tl.int64) * ROTARY_CACHE_STRIDE
        row1 = rotary_cache_ptr + p1.to(tl.int64) * ROTARY_CACHE_STRIDE
        row2 = rotary_cache_ptr + p2.to(tl.int64) * ROTARY_CACHE_STRIDE
        c0 = tl.load(row0 + off32).to(tl.float32)
        c1 = tl.load(row1 + off32).to(tl.float32)
        c2 = tl.load(row2 + off32).to(tl.float32)
        s0 = tl.load(row0 + off32 + HALF_ROPE).to(tl.float32)
        s1 = tl.load(row1 + off32 + HALF_ROPE).to(tl.float32)
        s2 = tl.load(row2 + off32 + HALF_ROPE).to(tl.float32)
        cos32 = tl.where(h_mask, c1, tl.where(w_mask, c2, c0))
        sin32 = tl.where(h_mask, s1, tl.where(w_mask, s2, s0))
        norm2 = tl.reshape(normalized, (1, BLOCK_D))
        first = tl.reshape(
            _q4_extract_slice(norm2, offsets=(0, 0), sizes=(1, HALF_ROPE), strides=(1, 1)),
            (HALF_ROPE,),
        )
        second = tl.reshape(
            _q4_extract_slice(norm2, offsets=(0, HALF_ROPE), sizes=(1, HALF_ROPE), strides=(1, 1)),
            (HALF_ROPE,),
        )
        first_cos = (first * cos32).to(tl.bfloat16)
        second_sin = (second * sin32).to(tl.bfloat16)
        second_cos = (second * cos32).to(tl.bfloat16)
        first_sin = (first * sin32).to(tl.bfloat16)
        rot_first = (first_cos - second_sin).to(tl.bfloat16)
        rot_second = (second_cos + first_sin).to(tl.bfloat16)
        rf2 = tl.reshape(rot_first, (1, HALF_ROPE))
        rs2 = tl.reshape(rot_second, (1, HALF_ROPE))
        out2 = _q4_insert_slice(norm2, rf2, offsets=(0, 0), sizes=(1, HALF_ROPE), strides=(1, 1))
        out2 = _q4_insert_slice(out2, rs2, offsets=(0, HALF_ROPE), sizes=(1, HALF_ROPE), strides=(1, 1))
        rotated = tl.reshape(out2, (BLOCK_D,))
        values = tl.where(dims < ROTARY_DIM, rotated, normalized)
        valid_slot = (compressed_slot >= 0) & (compressed_slot < COMPRESSED_NUM_SLOTS)
        slot = tl.minimum(tl.maximum(compressed_slot, 0), COMPRESSED_NUM_SLOTS - 1).to(tl.int64)
        destination = (
            compressed_cache_ptr
            + slot // COMPRESSED_PAGE_SIZE * COMPRESSED_STRIDE_BLOCK
            + slot % COMPRESSED_PAGE_SIZE * COMPRESSED_STRIDE_TOKEN
            + dims * COMPRESSED_STRIDE_DIM
        )
        tl.store(destination, values, mask=valid_slot & (dims < HEAD_DIM))
except Exception:  # pragma: no cover
    _compress_qsa_groups_fast_kernel = None
# [q4-qsa-compress-fast] end
'''

START_HOOK_OLD = 'python3 /workspace/deploy/apply_q4_gbsa_meta_tpl.py --apply 2>/dev/null || echo "[gbsa-meta-tpl] skipped"\n'
START_HOOK_NEW = START_HOOK_OLD + 'python3 /workspace/deploy/apply_q4_qsa_compress_fast.py --apply 2>/dev/null || echo "[qsa-compress-fast] skipped"\n'
START_EXPORT_OLD = "export Q4_QSA_GBSA_META_TPL=1\n"
START_EXPORT_NEW = START_EXPORT_OLD + "export Q4_QSA_COMPRESS_FAST=1\n"


def _syntax_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, "%s (line %s)" % (e.msg, e.lineno)


def status():
    src = open(QSA).read() if os.path.exists(QSA) else ""
    ok = all(m in src for m in (MARK, "_compress_qsa_groups_fast_kernel", "_q4_compress_kernel[(rows,)]"))
    print("[q4-qsa-compress-fast] qsa.py applied=%s" % ok)
    s = open(START).read() if os.path.exists(START) else ""
    hook = "apply_q4_qsa_compress_fast.py --apply" in s
    env = "export Q4_QSA_COMPRESS_FAST=1" in s
    print("[q4-qsa-compress-fast] start.sh hook=%s env=%s" % (hook, env))
    allok = ok and hook and env
    print("[q4-qsa-compress-fast] applied=%s" % allok)
    return 0 if allok else 1


def _apply_start():
    s = open(START).read()
    if "apply_q4_qsa_compress_fast.py --apply" not in s:
        if s.count(START_HOOK_OLD) != 1:
            print("[q4-qsa-compress-fast] start.sh hook anchor missing/dup (%d)" % s.count(START_HOOK_OLD))
            return False
        s = s.replace(START_HOOK_OLD, START_HOOK_NEW, 1)
    if "export Q4_QSA_COMPRESS_FAST=1" not in s:
        if s.count(START_EXPORT_OLD) != 1:
            print("[q4-qsa-compress-fast] start.sh export anchor missing/dup (%d)" % s.count(START_EXPORT_OLD))
            return False
        s = s.replace(START_EXPORT_OLD, START_EXPORT_NEW, 1)
    open(START, "w").write(s)
    return True


def apply():
    src = open(QSA).read()
    if all(m in src for m in (MARK, "_compress_qsa_groups_fast_kernel", "_q4_compress_kernel[(rows,)]")):
        if not _apply_start():
            return 5
        print("[q4-qsa-compress-fast] already applied")
        return status()
    if MARK in src or "_q4_compress_kernel" in src:
        print("[q4-qsa-compress-fast] PARTIAL state; refuse")
        return 2
    s0 = open(START).read()
    if "apply_q4_qsa_compress_fast.py --apply" not in s0 and s0.count(START_HOOK_OLD) != 1:
        print("[q4-qsa-compress-fast] start.sh hook anchor missing/dup (%d)" % s0.count(START_HOOK_OLD))
        return 5
    if "export Q4_QSA_COMPRESS_FAST=1" not in s0 and s0.count(START_EXPORT_OLD) != 1:
        print("[q4-qsa-compress-fast] start.sh export anchor missing/dup (%d)" % s0.count(START_EXPORT_OLD))
        return 5
    for name, old in (("IMPORT", IMPORT_OLD), ("LAUNCH", LAUNCH_OLD), ("APPENDIX", APP_OLD)):
        if src.count(old) != 1:
            print("[q4-qsa-compress-fast] anchor %s missing/dup (%d)" % (name, src.count(old)))
            return 3
    out = src.replace(IMPORT_OLD, IMPORT_NEW, 1)
    out = out.replace(LAUNCH_OLD, LAUNCH_NEW, 1)
    out = out.replace(APP_OLD, APP_NEW, 1)
    ok, err = _syntax_ok(out)
    if not ok:
        print("[q4-qsa-compress-fast] REFUSE syntax %s" % err)
        return 4
    if not os.path.exists(QSA + BAK):
        open(QSA + BAK, "w").write(src)
    open(QSA, "w").write(out)
    if not _apply_start():
        return 5
    print("[q4-qsa-compress-fast] patched qsa.py + start.sh (AST ok)")
    return status()


def revert():
    if os.path.exists(QSA + BAK):
        open(QSA, "w").write(open(QSA + BAK).read())
        print("[q4-qsa-compress-fast] reverted qsa.py")
    s = open(START).read()
    s = s.replace('python3 /workspace/deploy/apply_q4_qsa_compress_fast.py --apply 2>/dev/null || echo "[qsa-compress-fast] skipped"\n', "")
    s = s.replace("export Q4_QSA_COMPRESS_FAST=1\n", "")
    open(START, "w").write(s)
    print("[q4-qsa-compress-fast] cleaned start.sh hook/env")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
