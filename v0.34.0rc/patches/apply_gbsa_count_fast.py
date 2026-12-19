#!/usr/bin/env python3
"""C15: fuse QSA GBSA metadata count chain into one Triton kernel + cache cu_q.

`_prepare_gbsa` cache-miss path (about 5 generated metadata objects per step)
currently runs ~8 small torch ops per miss:
  token_to_req[:rows].to(int64)
  positions.add(1).clamp_min(0)
  raw.seq_lens[token_to_req]        (torch indexing, negative index = last row)
  torch.minimum(...).to(int32)
  floor_divide(GBSA_COMPRESS_RATIO)
  clamp_max(max_groups)
  unsqueeze(0).expand(num_kv_heads,-1).contiguous()
and allocates cu_q = arange(rows+1) every miss.

This patch (env Q4_FAST_GBSA_CNT=1) computes `visible` [rows] int32 and
`sparse_count` [num_kv_heads, rows] int32 in one Triton kernel and caches the
constant cu_q per rows.  Semantics mirror the torch chain exactly (including
negative token_to_req -> last request; non-negative clamp).

Usage: python3 apply_gbsa_count_fast.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "input_adapter.py")
BAK = ".orig_gbsacnt"
MARK = "[gbsa-cnt]"

IMPORT_OLD = "from __future__ import annotations\n\nfrom typing import Any\n"
IMPORT_NEW = "from __future__ import annotations\n\nimport os  # [gbsa-cnt]\nfrom typing import Any\n"

INIT_OLD = "        self._metadata_buffers: dict[tuple[object, ...], torch.Tensor] = {}\n"
INIT_NEW = "        self._metadata_buffers: dict[tuple[object, ...], torch.Tensor] = {}\n        self._gbsa_cu_q: dict[int, torch.Tensor] = {}\n"

MISS_OLD = """        # [prep-lazy] compute GBSA counts only on a cache miss
        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        # Match both Python indexing and the Triton preparation kernel: a
        # negative request index addresses from the end, so graph-padding -1
        # rows use the final request rather than request zero.
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO).clamp_max(max_groups)
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
"""
MISS_NEW = """        # [prep-lazy] compute GBSA counts only on a cache miss
        if os.environ.get("Q4_FAST_GBSA_CNT", "0") == "1":
            # [gbsa-cnt] one Triton kernel replaces the small-op chain
            visible = torch.empty(rows, dtype=torch.int32, device=positions.device)
            sparse_count = torch.empty((num_kv_heads, rows), dtype=torch.int32, device=positions.device)
            _q4_gbsa_counts_kernel[(triton.cdiv(rows, 256), num_kv_heads)](
                positions,
                raw.token_to_req[:rows],
                raw.seq_lens,
                visible,
                sparse_count,
                rows,
                requests,
                max_groups,
                GBSA_RATIO=GBSA_COMPRESS_RATIO,
                BLOCK=256,
            )
        else:
            token_to_req = raw.token_to_req[:rows].to(torch.int64)
            # Match both Python indexing and the Triton preparation kernel: a
            # negative request index addresses from the end, so graph-padding -1
            # rows use the final request rather than request zero.
            visible = torch.minimum(
                positions.add(1).clamp_min(0),
                raw.seq_lens[token_to_req],
            ).to(torch.int32)
            counts = visible.floor_divide(GBSA_COMPRESS_RATIO).clamp_max(max_groups)
            sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
"""

CUQ_OLD = "        cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)\n"
CUQ_NEW = """        cu_q = self._gbsa_cu_q.get(rows)
        if cu_q is None:
            cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
            self._gbsa_cu_q[rows] = cu_q
"""

APPENDIX = '''

# [gbsa-cnt] begin
try:
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _q4_gbsa_counts_kernel(
        pos_ptr,
        t2r_ptr,
        seqlens_ptr,
        visible_ptr,
        scount_ptr,
        rows,
        requests,
        max_groups,
        GBSA_RATIO: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        h = tl.program_id(1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < rows
        pos = tl.load(pos_ptr + offs, mask=mask, other=0).to(tl.int64)
        t2r = tl.load(t2r_ptr + offs, mask=mask, other=0).to(tl.int64)
        req = tl.where(t2r < 0, t2r + requests, t2r)
        req = tl.maximum(tl.minimum(req, requests - 1), 0)
        seq = tl.load(seqlens_ptr + req, mask=mask, other=0).to(tl.int64)
        vis = tl.minimum(tl.maximum(pos + 1, 0), seq)
        cnt = tl.minimum(vis // GBSA_RATIO, max_groups)
        if h == 0:
            tl.store(visible_ptr + offs, vis.to(tl.int32), mask=mask)
        tl.store(scount_ptr + h * rows + offs, cnt.to(tl.int32), mask=mask)
except Exception:  # pragma: no cover
    _q4_gbsa_counts_kernel = None
# [gbsa-cnt] end
'''


def _patched(src):
    return MARK in src and "_q4_gbsa_counts_kernel" in src and MISS_NEW in src and CUQ_NEW in src


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[gbsa-cnt] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[gbsa-cnt] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[gbsa-cnt] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[gbsa-cnt] already applied")
        return status()
    for name, anchor in [("import", IMPORT_OLD), ("init", INIT_OLD), ("miss", MISS_OLD), ("cuq", CUQ_OLD)]:
        if anchor not in src:
            print("[gbsa-cnt] ANCHOR MISSING %s" % name)
            return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(IMPORT_OLD, IMPORT_NEW, 1).replace(INIT_OLD, INIT_NEW, 1)
    out = out.replace(MISS_OLD, MISS_NEW, 1).replace(CUQ_OLD, CUQ_NEW, 1)
    out = out.rstrip("\n") + "\n" + APPENDIX
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[gbsa-cnt] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[gbsa-cnt] input_adapter.py: fused GBSA count kernel + cu_q cache (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if _patched(src):
        out = src.replace(IMPORT_NEW, IMPORT_OLD, 1).replace(INIT_NEW, INIT_OLD, 1)
        out = out.replace(MISS_NEW, MISS_OLD, 1).replace(CUQ_NEW, CUQ_OLD, 1)
        idx = out.find("\n# [gbsa-cnt] begin")
        if idx >= 0:
            end = out.find("# [gbsa-cnt] end", idx)
            if end >= 0:
                out = out[:idx] + out[end + len("# [gbsa-cnt] end"):]
        out = out.rstrip("\n") + "\n"
        if _syntax_ok(out)[0]:
            open(FILE, "w").write(out)
            return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[gbsa-cnt] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
