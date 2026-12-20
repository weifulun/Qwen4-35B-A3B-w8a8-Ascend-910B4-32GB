#!/usr/bin/env python3
"""opt2-genopt G6: fused post-all-gather layout copy for 2D dim=-1 gather on NPU.

Why
---
`tensor_model_parallel_all_gather(x, dim=-1)` on 2D [A, B] goes through
`DeviceCommunicatorBase.all_gather`: `all_gather_into_tensor` into [world*A, B], then
`reshape(world,A,B).movedim(0,1).reshape(A, world*B)` whose non-contiguous reshape
runs an aclnn Transpose copy. In 109 v2 trace the Transpose kernels:
  draft decode (8,4,256)x4/step + draft prefill (8,6,256) + (8,24,256) + target lm_head
  (8,6,31040) -> 0.122 ms/step trace (prof2 v2: Transpose 0.122; adder: MTP gather 0.095).
108 microbench (`bench/test_fused_allgather_layout.py`, NPUGraph slope, exact=True):
  [8,4,256] 11.09 -> 0.61us; [8,6,256] 11.07 -> 1.17; [8,24,256] 11.41 -> 2.24;
  [8,6,31040] 8.42 -> 6.41; [8,4,2048] 7.49 -> 0.94; [2,6,2048] fp32 7.62 -> 0.11
  => est -0.063ms/step device (4x10.5 + 9.9 + 9.2 + 2.0 us), bit-exact copy.

Patch (Ascend-only, env-gated, idempotent, byte-identical revert):
  vllm-ascend/vllm_ascend/distributed/device_communicators/npu_communicator.py
    + Triton kernel `_q4_ag_layout_kernel` + helper `_q4_fused_ag_layout`;
      NPUCommunicator.all_gather: if env Q4_FUSED_AG_LAYOUT=1, input 2D, dim==1,
      dtype bf16/fp16/fp32, contiguous, world>1 -> all_gather_into_tensor + Triton layout
      copy; else super().all_gather(input_, dim).
Usage: python3 apply_fused_ag_layout.py [--apply|--revert|--status|--check]; Q4_WS default /vllm-workspace
"""
import ast, os, shutil, sys
WS = os.environ.get("Q4_WS", "/vllm-workspace")
F = os.path.join(WS, "vllm-ascend/vllm_ascend/distributed/device_communicators/npu_communicator.py")
ENV_NAME = "Q4_FUSED_AG_LAYOUT"
ANCHOR_IMPORT = "from vllm_ascend.distributed.device_communicators.mxfp8_all_reduce import Mxfp8AllReduce\n"
ANCHOR_METHOD = "    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:\n"
CODE = '''
# [fused-ag-layout] Triton copy [world, A, B] -> [A, world*B] replaces movedim+contiguous
import os as _q4_ag_os  # [fused-ag-layout]
from vllm.triton_utils import tl, triton  # [fused-ag-layout]

_Q4_FUSED_AG_LAYOUT = _q4_ag_os.environ.get("Q4_FUSED_AG_LAYOUT", "0") == "1"


@triton.jit
def _q4_ag_layout_kernel(src_ptr, dst_ptr, A, B, world, ntiles, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tile = pid % ntiles
    pid2 = pid // ntiles
    a = pid2 % A
    r = pid2 // A
    b = tile * BLOCK + tl.arange(0, BLOCK)
    mask = b < B
    v = tl.load(src_ptr + (r * A + a) * B + b, mask=mask)
    tl.store(dst_ptr + a * (world * B) + r * B + b, v, mask=mask)


def _q4_fused_ag_layout(input_: torch.Tensor, world_size: int, group):
    """Return fused all_gather result for 2D dim=1, or None to fallback."""
    if not _Q4_FUSED_AG_LAYOUT or world_size <= 1:
        return None
    if input_.dim() != 2 or input_.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if not input_.is_contiguous():
        return None
    A, B = int(input_.shape[0]), int(input_.shape[1])
    if A <= 0 or B <= 0:
        return None
    output_tensor = torch.empty((A * world_size, B), dtype=input_.dtype, device=input_.device)
    dist.all_gather_into_tensor(output_tensor, input_, group=group)
    out = torch.empty((A, world_size * B), dtype=input_.dtype, device=input_.device)
    BLOCK = 4096
    ntiles = triton.cdiv(B, BLOCK)
    _q4_ag_layout_kernel[(world_size * A * ntiles,)](
        output_tensor, out, A, B, world_size, ntiles, BLOCK=BLOCK, num_warps=4
    )
    return out

'''
METHOD = '''    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # [fused-ag-layout] 2D last-dim gather: fused Triton layout copy after HCCL
        if _Q4_FUSED_AG_LAYOUT and input_.dim() == 2:
            d = dim if dim >= 0 else dim + 2
            if d == 1:
                fused = _q4_fused_ag_layout(input_, self.world_size, self.device_group)
                if fused is not None:
                    return fused
        return super().all_gather(input_, dim)

'''

def _read(f):
    return open(f, "rb").read().decode("utf-8")

def _write_like(f, text):
    raw = open(f, "rb").read()
    if b"\r\n" in raw:
        open(f, "wb").write(text.replace("\n", "\r\n").encode("utf-8"))
    else:
        open(f, "wb").write(text.encode("utf-8"))

def check():
    if not os.path.isfile(F):
        return False, "MISSING"
    s = _read(F)
    try:
        ast.parse(s)
    except SyntaxError as e:
        return False, "syntax %s:%s" % (e.lineno, e.msg)
    ok = ("_q4_ag_layout_kernel" in s and "def all_gather(self, input_" in s
          and "def _q4_fused_ag_layout" in s)
    return ok, ""

def status():
    ok, msg = check()
    print("[aglay] %s (env %s=%s)" % (msg, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    print("[aglay] status: patched=%s (env %s=%s)" % (ok, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    return 0 if ok else 1

def apply():
    if not os.path.isfile(F):
        print("[aglay] MISSING %s" % F); return 2
    s = _read(F)
    ok, msg = check()
    if ok:
        print("[aglay] already patched"); return status()
    if msg:
        print("[aglay] REFUSE %s" % msg); return 4
    if s.count(ANCHOR_IMPORT) != 1 or s.count(ANCHOR_METHOD) != 1:
        print("[aglay] anchor count import=%d meth=%d" % (s.count(ANCHOR_IMPORT), s.count(ANCHOR_METHOD))); return 3
    if "self.device_group" not in s:
        print("[aglay] WARN self.device_group not found in file (inherited attr; still proceeding)")
    out = s.replace(ANCHOR_IMPORT, ANCHOR_IMPORT + CODE, 1).replace(ANCHOR_METHOD, METHOD + ANCHOR_METHOD, 1)
    try:
        ast.parse(out)
    except SyntaxError as e:
        print("[aglay] REFUSE syntax %s:%s" % (e.lineno, e.msg)); return 4
    bak = F + ".orig_aglay"
    if not os.path.exists(bak):
        shutil.copyfile(F, bak)
    _write_like(F, out)
    print("[aglay] npu_communicator.py patched")
    return status()

def revert():
    bak = F + ".orig_aglay"
    if os.path.exists(bak):
        shutil.copyfile(bak, F); print("[aglay] restored backup"); return 1
    s = _read(F)
    if "def all_gather(self, input_" in s:
        out = s.replace(METHOD, "", 1).replace(CODE, "", 1)
        _write_like(F, out); print("[aglay] removed patch"); return 1
    return 0

if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[aglay] reverted %d file(s)" % revert()); sys.exit(0)
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
