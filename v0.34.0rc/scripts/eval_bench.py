#!/usr/bin/env python3
"""Accuracy harness for Qwen4-35B-A3B: GSM8K + GPQA-diamond over OpenAI-compatible API.

stdlib only. Deterministic sampling. Threaded concurrency.
Usage:
  python3 eval_bench.py --base http://127.0.0.1:8088 --suite gsm8k --limit 300 \
      --concurrency 8 --thinking 1 --max-tokens 2048 --tag bf16
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request

DATA = os.path.dirname(os.path.abspath(__file__))


def load_gsm8k(limit, seed):
    rows = [json.loads(l) for l in open(os.path.join(DATA, "gsm8k_test.jsonl"))]
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def load_gpqa(limit, seed):
    raw = list(csv.DictReader(open(os.path.join(DATA, "gpqa_diamond.csv"))))
    items = []
    rng = random.Random(seed)
    for i, r in enumerate(raw):
        opts = [r["Correct Answer"], r["Incorrect Answer 1"],
                r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        opts = [o.strip() for o in opts]
        order = list(range(4))
        random.Random(seed + i).shuffle(order)
        choices = [opts[j] for j in order]
        correct_letter = "ABCD"[order.index(0)]
        items.append({
            "question": r["Question"].strip(),
            "choices": choices,
            "gold": correct_letter,
            "subdomain": r.get("Subdomain", ""),
        })
    rng.shuffle(items)
    return items[:limit]


def gsm8k_prompt(q):
    return ("请逐步推理解答下面的数学题，推理过程简要。"
            "最后一行必须严格以 `#### 答案` 的形式给出最终数值（不要带单位）。\n\n"
            "题目：" + q)


def gpqa_prompt(it):
    body = it["question"] + "\n\n选项：\n" + "\n".join(
        "%s. %s" % ("ABCD"[i], c) for i, c in enumerate(it["choices"]))
    return ("以下是一道单项选择题，请逐步推理，最后一行必须严格写成 `答案：X`"
            "（X 为 A/B/C/D 之一，且只选一个）。\n\n" + body)


NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")
ANS_RE = re.compile(r"####\s*(?:答案\s*[:：]?\s*)?[*_`$]*\s*([-+]?\d[\d,]*\.?\d*)")
ANS_CN = re.compile(r"(?:最终答案|答案是|答案)[：:\s]*[*_`$]*\s*([-+]?\d[\d,]*\.?\d*)")
LET_PATS = [
    re.compile(r"答案\s*[:：]\s*[*_`]*\s*[（(]?([A-D])[)）]?"),
    re.compile(r"(?:正确选项|应选|故选|选择)\s*(?:是|为)?\s*[:：]?\s*[*_`]*\s*[（(]?([A-D])[)）]"),
    re.compile(r"(?:^|\n)\s*(?:答案|Answer)\s*[:：]?\s*[（(]?([A-D])\b", re.I),
    re.compile(r"\*\*([A-D])[.、)）]"),
    re.compile(r"(?:^|\n)\s*[（(]?([A-D])[)）]\s*[.、]?\s*(?:$|\n)"),
]


def norm_num(s):
    if s is None:
        return None
    s = s.replace(",", "").strip()
    try:
        f = float(s)
    except ValueError:
        return None
    return int(f) if f == int(f) else f


def is_correct(pred, gold):
    if pred is None:
        return False
    gn = norm_num(gold) if isinstance(gold, str) else gold
    if isinstance(pred, (int, float)) and isinstance(gn, (int, float)):
        return abs(float(pred) - float(gn)) < 1e-6
    return str(pred).strip().upper() == str(gold).strip().upper()


def extract_gsm8k(text):
    for rx in (ANS_RE, ANS_CN):
        m = rx.findall(text)
        if m:
            return norm_num(m[-1])
    # last resort: last number in the final non-empty line
    lines = [l for l in text.splitlines() if l.strip()]
    for line in reversed(lines[-3:]):
        nums = NUM_RE.findall(line)
        if nums:
            return norm_num(nums[-1])
    nums = NUM_RE.findall(text)
    return norm_num(nums[-1]) if nums else None


def _norm_for_match(t):
    return re.sub(r"\s+", "", t).lower()


def extract_letter(text, item=None):
    for rx in LET_PATS:
        m = rx.findall(text)
        if m:
            return m[-1].upper()
    # fallback: match choice body text inside the answer tail
    if item is not None and item.get("choices"):
        tail = _norm_for_match(text[-1200:])
        hits = []
        for i, ch in enumerate(item["choices"]):
            key = _norm_for_match(ch)[:60]
            if len(key) >= 8 and key in tail:
                hits.append("ABCD"[i])
        if len(hits) == 1:
            return hits[0]
    return None


def chat(base, model, messages, max_tokens, thinking):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if max_tokens and int(max_tokens) > 0:
        payload["max_tokens"] = int(max_tokens)
    else:
        payload["max_tokens"] = 1048576  # no budget: allow full model context
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        body = json.loads(r.read().decode())
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    text = content if content.strip() else reasoning
    return text, body.get("usage", {}), time.time() - t0


def run(items, build_msgs, judge, args):
    results = [None] * len(items)
    lock = threading.Lock()
    idx = [0]
    done = [0]
    t_start = time.time()

    def worker():
        while True:
            with lock:
                i = idx[0]
                idx[0] += 1
            if i >= len(items):
                return
            it = items[i]
            rec = {"i": i}
            try:
                text, usage, dt = chat(args.base, args.model, build_msgs(it),
                                       args.max_tokens, args.thinking)
                pred = judge(text, it)
                gold = it["gold"]
                rec.update({"gold": gold, "pred": pred, "ok": is_correct(pred, gold),
                            "usage": usage, "sec": round(dt, 1),
                            "tail": text[-300:]})
            except Exception as e:
                rec.update({"pred": None, "ok": False, "error": repr(e)[:200]})
            results[i] = rec
            with lock:
                done[0] += 1
                if done[0] % 25 == 0 or done[0] == len(items):
                    acc = sum(1 for r in results if r and r["ok"]) / done[0]
                    el = time.time() - t_start
                    print("  [%d/%d] acc=%.3f  %.0fs" % (done[0], len(items), acc, el),
                          flush=True)

    ths = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8088")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--suite", default="gsm8k", choices=["gsm8k", "gpqa", "both"])
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--gpqa-limit", type=int, default=198)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    summary = {}
    suites = ["gsm8k", "gpqa"] if args.suite == "both" else [args.suite]

    for s in suites:
        t0 = time.time()
        if s == "gsm8k":
            items = load_gsm8k(args.limit, args.seed)
            build = lambda it: [{"role": "user", "content": gsm8k_prompt(it["question"])}]
            judge = lambda text, it: extract_gsm8k(text)
        else:
            items = load_gpqa(args.gpqa_limit, args.seed)
            build = lambda it: [{"role": "user", "content": gpqa_prompt(it)}]
            judge = lambda text, it: extract_letter(text, it)

        print("== %s: %d items, concurrency %d, thinking=%d, max_tokens=%d =="
              % (s, len(items), args.concurrency, args.thinking, args.max_tokens))
        res = run(items, build, judge, args)
        ok = sum(1 for r in res if r and r["ok"])
        n = len(items)
        acc = ok / n if n else 0
        noans = sum(1 for r in res if r and r["pred"] is None and not r.get("error"))
        err = sum(1 for r in res if r and r.get("error"))
        toks = sum(r["usage"].get("completion_tokens", 0) for r in res if r and r.get("usage"))
        el = time.time() - t0
        se = (acc * (1 - acc) / n) ** 0.5 if n else 0
        print("== %s RESULT: acc=%.4f (%d/%d) +-%.3f | no-answer=%d errors=%d | "
              "completion=%d tok in %.0fs ==" % (s, acc, ok, n, 1.96 * se, noans, err, toks, el))
        summary[s] = {"acc": acc, "ok": ok, "n": n, "no_answer": noans,
                      "errors": err, "completion_tokens": toks, "seconds": round(el),
                      "stderr95": round(1.96 * se, 4)}

        out = "/data/qwen4-eval/%s_%s_%s.jsonl" % (args.tag, s, time.strftime("%H%M"))
        with open(out, "w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("   items -> %s\n" % out, flush=True)

    print("== SUMMARY %s ==" % args.tag)
    print(json.dumps(summary, indent=2))
    with open("/data/qwen4-eval/%s_summary_%s.json" % (args.tag, time.strftime("%H%M")), "w") as f:
        json.dump({"tag": args.tag, "args": vars(args), "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
