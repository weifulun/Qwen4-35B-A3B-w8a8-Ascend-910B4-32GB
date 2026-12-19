#!/usr/bin/env python3
"""Small GSM8K smoke accuracy check against a running vLLM service.

Usage: python3 gsm8k_smoke.py <base_url> <model> [n] [offset]
Reads $GSM8K_JSONL (default /tmp/gsm8k_test.jsonl), each line {"question","gold"}.
Prompt: zero-shot, enable_thinking=False, temperature=0, max_tokens=512.
Extracts the final number (prefer after '####', else last number) and compares
with gold. Prints per-question failures and a summary line.
"""
import json
import os
import re
import sys
import time
import urllib.request

BASE = sys.argv[1]
MODEL = sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 50
OFF = int(sys.argv[4]) if len(sys.argv) > 4 else 0
PATH = os.environ.get("GSM8K_JSONL", "/tmp/gsm8k_test.jsonl")


def norm_num(s):
    s = s.replace(",", "").strip()
    try:
        f = float(s)
        return str(int(f)) if abs(f - round(f)) < 1e-9 else ("%.6g" % f)
    except Exception:
        return s


def extract(text):
    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
        if nums:
            return norm_num(nums[-1])
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return norm_num(nums[-1]) if nums else "?"


def ask(q):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "Solve the following math problem. Give the final numerical answer after '####'.\n\n" + q}
        ],
        "max_tokens": 512,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        body = json.loads(r.read().decode())
    dt = time.time() - t0
    m = body["choices"][0]["message"]
    return (m.get("content") or "") + (("\n" + m.get("reasoning_content")) if m.get("reasoning_content") else ""), dt, body["usage"]["completion_tokens"]


rows = [json.loads(l) for l in open(PATH) if l.strip()]
rows = rows[OFF:OFF + N]
ok = 0
fail = []
t_all = 0.0
tok_all = 0
for i, r in enumerate(rows):
    try:
        txt, dt, ct = ask(r["question"])
        pred = extract(txt)
        gold = norm_num(str(r["gold"]))
        good = pred == gold
        ok += good
        t_all += dt; tok_all += ct
        if not good:
            fail.append((OFF + i, gold, pred))
            print("FAIL q%d gold=%s pred=%s %.1fs %d tok" % (OFF + i, gold, pred, dt, ct), flush=True)
    except Exception as e:  # noqa: BLE001
        fail.append((OFF + i, r["gold"], "ERR:%s" % str(e)[:60]))
        print("ERR q%d: %s" % (OFF + i, str(e)[:120]), flush=True)
    if (i + 1) % 10 == 0:
        print("progress %d/%d ok=%d avg=%.1fs" % (i + 1, len(rows), ok, t_all / (i + 1)), flush=True)
print("GSM8K_SMOKE n=%d offset=%d correct=%d acc=%.1f%% avg_lat=%.1fs avg_tok=%.0f fails=%s" % (
    len(rows), OFF, ok, 100.0 * ok / max(1, len(rows)), t_all / max(1, len(rows)), tok_all / max(1, len(rows)), fail), flush=True)
