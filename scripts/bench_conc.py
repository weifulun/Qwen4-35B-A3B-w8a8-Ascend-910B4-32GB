#!/usr/bin/env python3
"""Concurrency sweep bench for an OpenAI-compatible vLLM endpoint.

Usage: bench_conc.py <base_url> <model_name> <tag> [conc_list] [max_tokens]
Each concurrency level fires N simultaneous requests (chat prompt), reports
wall time, aggregate tok/s and per-request decode tok/s.
"""
import json
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090"
NAME = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-w8a8-dp2tp4"
TAG = sys.argv[3] if len(sys.argv) > 3 else "bench"
CONC = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else "1,8,16,32".split(","))]
MAXTOK = int(sys.argv[5]) if len(sys.argv) > 5 else 512

PROMPT = "一个刚入行的工程师问：做推理优化应该先学什么？请给出具体建议。"


def call(prompt, max_tokens=MAXTOK):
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
    with urllib.request.urlopen(req, timeout=1800) as r:
        body = json.loads(r.read().decode())
    dt = time.time() - t0
    u = body["usage"]
    return dt, u["completion_tokens"], u.get("prompt_tokens", 0)


def run_level(n):
    out = []
    lock = threading.Lock()

    def worker(i):
        try:
            dt, ct, pt = call(PROMPT)
            with lock:
                out.append((dt, ct, pt, True))
        except Exception as e:  # noqa: BLE001
            with lock:
                out.append((0.0, 0, 0, False))
                print("    err:", repr(e)[:120])

    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.time() - t0
    ok = [o for o in out if o[3]]
    tot = sum(o[1] for o in ok)
    agg = tot / wall if wall else 0.0
    per = sum(o[1] / o[0] for o in ok) / len(ok) if ok else 0.0
    print("  [%s] c%-3d %2d/%d ok  wall %6.1fs  agg %8.1f tok/s  per-stream %6.1f tok/s"
          % (TAG, n, len(ok), n, wall, agg, per))
    if ok:
        print("       tok: min %d max %d mean %.0f" % (
            min(o[1] for o in ok), max(o[1] for o in ok), tot / len(ok)))
    return agg, per


def main():
    print("[%s] concurrency sweep %s  max_tokens=%d" % (TAG, CONC, MAXTOK))
    call(PROMPT, 32)  # warmup
    res = {}
    for n in CONC:
        agg, per = run_level(n)
        res[n] = agg
    print("\n[%s] SUMMARY: " % TAG + "  ".join("c%d=%.1f" % (k, v) for k, v in res.items()))
    print("[%s] JSON: %s" % (TAG, json.dumps(res)))


if __name__ == "__main__":
    main()
