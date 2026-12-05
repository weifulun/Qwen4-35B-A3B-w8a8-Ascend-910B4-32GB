#!/usr/bin/env python3
"""Throughput bench: sequential + concurrent decode tok/s."""
import json
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8088"
NAME = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b"
TAG = sys.argv[3] if len(sys.argv) > 3 else "bench"

PROMPTS = {
    "essay": "写一篇 500 字左右的议论文，论述开源模型对 AI 产业的影响。",
    "code": "用 Python 实现一个 LRU 缓存类，包含 get/put，并给出使用示例。",
    "chat": "一个刚入行的工程师问：做推理优化应该先学什么？请给出具体建议。",
}


def call(prompt, max_tokens=512):
    payload = {
        "model": NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        body = json.loads(r.read().decode())
    dt = time.time() - t0
    u = body["usage"]
    return dt, u["completion_tokens"], u.get("prompt_tokens", 0)


print("[%s] sequential" % TAG)
res = {}
for k, p in PROMPTS.items():
    dt, ct, pt = call(p)
    tps = ct / dt
    res[k] = tps
    print("  %-6s %6.1fs  %4d tok  %5.1f tok/s" % (k, dt, ct, tps))

print("[%s] concurrency 8" % TAG)
out = []


def worker(i):
    try:
        dt, ct, pt = call(PROMPTS["chat"])
        out.append((dt, ct))
    except Exception as e:
        out.append((0, 0))


t0 = time.time()
ths = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
[t.start() for t in ths]
[t.join() for t in ths]
wall = time.time() - t0
tot = sum(c for _, c in out)
ok = len([1 for _, c in out if c > 0])
print("  %d/8 ok  wall %.1fs  aggregate %d tok  %.1f tok/s"
      % (ok, wall, tot, tot / wall if wall else 0))

print("\n[%s] summary: essay %.1f / code %.1f / chat %.1f tok/s (single-stream)"
      % (TAG, res["essay"], res["code"], res["chat"]))
