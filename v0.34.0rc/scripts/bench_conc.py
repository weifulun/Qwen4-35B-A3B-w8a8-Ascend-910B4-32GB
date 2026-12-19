#!/usr/bin/env python3
"""Concurrency sweep: c1/c8/c16/c32 aggregate decode tok/s (512 tok, temp 0)."""
import json
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8088"
NAME = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-w8a8"
TAG = sys.argv[3] if len(sys.argv) > 3 else "conc"
CONCS = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["1", "8", "16", "32"])]
PROMPT = "一个刚入行的工程师问：做推理优化应该先学什么？请给出具体建议。"


def call():
    payload = {
        "model": NAME,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 512,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        body = json.loads(r.read().decode())
    u = body["usage"]
    return time.time() - t0, u["completion_tokens"]


for c in CONCS:
    out = []

    def worker(i):
        try:
            out.append(call())
        except Exception as e:  # noqa: BLE001
            out.append((0.0, 0))

    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.time() - t0
    tot = sum(x[1] for x in out)
    ok = sum(1 for x in out if x[1] > 0)
    print("[%s] c%-2d ok=%d/%d wall=%.1fs aggregate=%d tok %.1f tok/s (avg req %.2fs)"
          % (TAG, c, ok, c, wall, tot, tot / wall if wall else 0, sum(x[0] for x in out) / c))
