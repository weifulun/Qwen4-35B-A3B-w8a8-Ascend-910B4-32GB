#!/usr/bin/env python3
"""MoE-content smoke test for 109 A/B arms.

Sends a decode request that exercises all 40 MoE layers and checks that the
answer is coherent Chinese (not gibberish) and mentions MoE/expert concepts.

Usage: python3 smoke_moe.py [BASE_URL] [MODEL]
Exit 0 only if the output passes basic health checks.
"""
import json
import re
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8088"
NAME = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-w8a8"
PROMPT = "请用中文简要解释 MoE（混合专家）模型的基本原理和主要优势。"


def main():
    payload = {
        "model": NAME,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 300,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read().decode())
    dt = time.time() - t0
    msg = body["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    usage = body.get("usage", {})
    print("[moe] %.1fs completion_tokens=%s" % (dt, usage.get("completion_tokens")))
    print(txt[:1200])
    ok = True
    if len(txt) < 40:
        print("[moe] FAIL: output too short (%d chars)" % len(txt))
        ok = False
    if "\ufffd" in txt:
        print("[moe] FAIL: replacement character (garbled)")
        ok = False
    # basic coherence: no control characters other than whitespace
    # (allow CJK punctuation, arrows, markdown symbols and emoji)
    bad = sum(1 for ch in txt if ord(ch) < 32 and ch not in "\n\r\t")
    if bad > 0:
        print("[moe] FAIL: %d control chars" % bad)
        ok = False
    if not re.search(r"专家|MoE|moe", txt):
        print("[moe] FAIL: no MoE/expert keyword")
        ok = False
    # repeated-character garbage check
    if re.search(r"(.)\1{24,}", txt):
        print("[moe] FAIL: long repeated character run")
        ok = False
    print("[moe] %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
