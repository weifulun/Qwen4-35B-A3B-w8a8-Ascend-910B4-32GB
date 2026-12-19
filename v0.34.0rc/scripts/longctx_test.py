#!/usr/bin/env python3
"""1M-context configuration functional test: long prompt needle + streaming TTFT.

Usage: python3 longctx_test.py <base_url> <model> [target_words] [needle_pos_frac]
Builds a ~target_words-word document (≈1.3 tokens/word), embeds a needle near the
middle, asks for it, streams SSE to measure TTFT and decode tok/s.
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8088"
NAME = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-w8a8"
TARGET_WORDS = int(sys.argv[3]) if len(sys.argv) > 3 else 9500
FRAC = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
NEEDLE = "The verification token for this long-context test is QWEN4-ONE-M-CONTEXT-OK-7731."
SENT = ("This is a long filler paragraph for context-window validation; it contains ordinary words "
        "about distributed systems, model inference and general engineering topics. ")

words_per_sent = len(SENT.split())
needle_at = int(TARGET_WORDS * FRAC)
parts = []
cur = 0
while cur < TARGET_WORDS:
    if cur >= needle_at and needle_at >= 0:
        parts.append(NEEDLE)
        needle_at = -1
        cur += len(NEEDLE.split())
        continue
    parts.append(SENT)
    cur += words_per_sent
if needle_at >= 0:
    parts.append(NEEDLE)
doc = " ".join(parts)
prompt = (doc + "\n\nQuestion: What is the verification token mentioned in the document above? "
          "Reply with the token only.")
print("doc words=%d approx prompt chars=%d" % (len(doc.split()), len(prompt)), flush=True)

payload = {
    "model": NAME,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
first = None
chunks = []
usage = None
try:
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                piece = ch.get("delta", {}).get("content") or ""
                if piece:
                    if first is None:
                        first = time.time()
                    chunks.append(piece)
    t_end = time.time()
    text = "".join(chunks)
    ttft = (first - t0) if first is not None else -1
    pt = usage["prompt_tokens"] if usage else -1
    ct = usage["completion_tokens"] if usage else len(text)
    if pt <= 0:
        # fallback: non-stream request just for usage accounting
        payload2 = dict(payload); payload2["stream"] = False; payload2.pop("stream_options", None)
        req2 = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload2).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req2, timeout=1800) as r2:
            b2 = json.loads(r2.read().decode())
        u2 = b2.get("usage", {})
        pt = u2.get("prompt_tokens", pt); ct = u2.get("completion_tokens", ct)
    dec_tps = ct / (t_end - first) if (first and t_end > first and ct) else 0
    print("PROMPT_TOKENS", pt, "COMPLETION_TOKENS", ct)
    print("TTFT_s %.2f TOTAL_s %.2f DECODE_tok_s %.2f" % (ttft, t_end - t0, dec_tps))
    print("OUTPUT:", repr(text[:200]))
    needle_ok = "QWEN4-ONE-M-CONTEXT-OK-7731" in text
    print("NEEDLE_OK", needle_ok)
    print("LONGCTX_TEST", "PASS" if (needle_ok and pt > 8000) else "FAIL")
except Exception as e:
    print("LONGCTX_TEST FAIL error:", type(e).__name__, e)
    sys.exit(1)
