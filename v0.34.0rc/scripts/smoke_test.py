#!/usr/bin/env python3
"""Smoke test for Qwen4-35B-A3B-W8A8 (109): text 1+1=2 and red-image recognition.

Usage: python3 smoke_test.py [BASE_URL] [MODEL] [RED_PNG_PATH]
Default: http://127.0.0.1:8088 qwen4-35b-a3b-w8a8 /data/qwen4-034-deploy/smoke_red.png
Exit code 0 only if both checks pass.
"""
import base64
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8088"
NAME = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-w8a8"
RED_PNG = sys.argv[3] if len(sys.argv) > 3 else "/data/qwen4-034-deploy/smoke_red.png"


def post(payload, timeout=600):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return body, time.time() - t0


def content_of(body):
    msg = body["choices"][0]["message"]
    return msg.get("content") or msg.get("reasoning_content") or ""


def ask_text(prompt, max_tokens=32):
    payload = {
        "model": NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return post(payload)


def ask_image(png_path, prompt, max_tokens=32):
    with open(png_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    payload = {
        "model": NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return post(payload)


def main():
    ok = True

    body, dt = ask_text("1+1=? 只回答数字，不要解释。")
    txt = content_of(body).strip()
    print("[text] 1+1: %.1fs -> %r" % (dt, txt[:200]))
    if "2" not in txt:
        print("[text] FAIL: expected 2")
        ok = False
    else:
        print("[text] PASS: 1+1=2")
    print("[text] usage=%s" % body.get("usage"))

    body, dt = ask_image(RED_PNG, "What is the color of this image? Answer with one English color word.")
    txt = content_of(body).strip()
    print("[image] red.png: %.1fs -> %r" % (dt, txt[:200]))
    if "red" in txt.lower():
        print("[image] PASS: Red -> %s" % txt)
    else:
        print("[image] FAIL: expected Red")
        ok = False
    print("[image] usage=%s" % body.get("usage"))

    print("SMOKE %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
