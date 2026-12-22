#!/usr/bin/env python3
"""Static mock for R13 A1-graph v3 (apply_q4_lmhead_graph_v3.py): run after apply."""
import os
ROOT=os.environ.get("Q4_WS","/vllm-workspace"); START=os.environ.get("Q4_START","/workspace/deploy/start.sh")
bad=0
def chk(c,m):
    global bad
    print(("PASS " if c else "FAIL ")+m, flush=True)
    if not c: bad+=1
p=os.path.join(ROOT,"vllm-ascend/vllm_ascend/worker/v2/model_states/default.py"); s=open(p).read()
chk("def compute_sample_logits(self, hidden_states: torch.Tensor)" in s, "compute_sample_logits override")
chk("_Q4_LMHEAD_GRAPH_TARGET_ROWS = 6" in s, "target rows == 6 only (c1)")
chk("_Q4_LMHEAD_GRAPH_INIT_TRIED" in s and "pre-captured" in s, "single pre-capture at first call")
chk("if rows != trows:\n            return None" in s, "non-6 rows -> eager (c4/c8 fallback)")
chk("_s.synchronize()" in s and "torch.npu.synchronize()" not in s, "stream sync only")
chk("_Q4_LMHEAD_GRAPH_FAILED" in s, "failed cache")
chk("g.capture_begin()" in s and "g.replay()" in s and "in_buf.copy_(hidden_states)" in s, "capture/replay/copy")
chk("export Q4_LMHEAD_GRAPH=1" in open(START).read(), "start export")
try:
    compile(s,p,"exec"); chk(True,"py compile ok")
except Exception as e: chk(False,"compile: "+str(e))
print("RESULT", "ALL_OK" if bad==0 else ("FAIL bad=%d"%bad), flush=True)
