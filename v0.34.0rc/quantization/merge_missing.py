# -*- coding: utf-8 -*-
"""Complete the msmodelslim W8A8 checkpoint (v2).

The custom Qwen4 adapter quantizes the fused expert tensors after converting them to per-expert
nn.Linear layers, so the *fused* `mlp.experts.gate_up_proj` / `mlp.experts.down_proj` tensors must
NOT be restored from the BF16 source. Everything that lives outside the 40 decoder layers
(PLE/Engram sharded ngram table, MTP head, embed_tokens, lm_head) is copied verbatim and marked
FLOAT in quant_model_description.json.

Rebuilds quant_model_weights.safetensors.index.json from the actual part headers.
"""
import glob
import json
import os
import re
import sys

from safetensors import safe_open
from safetensors.torch import save_file

SRC = sys.argv[1] if len(sys.argv) > 1 else "/workspace/models/Qwen4-35B-A3B"
DST = sys.argv[2] if len(sys.argv) > 2 else "/workspace/models/Qwen4-35B-A3B-w8a8-mtp"
DESC = os.path.join(DST, "quant_model_description.json")
IDX = os.path.join(DST, "quant_model_weights.safetensors.index.json")
FUSED = re.compile(r"^model\.language_model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$")

# drop any stale merge part from a previous (incorrect) run
for p in glob.glob(os.path.join(DST, "quant_model_weights-*of*.safetensors")):
    with safe_open(p, framework="pt") as f:
        ks = list(f.keys())
    if len(ks) < 2000:  # saver parts have >=4000 keys; merge parts have <=50
        print("removing stale merge part", os.path.basename(p))
        os.remove(p)

desc = json.load(open(DESC))
desc.pop("version", None)
for k in [k for k in desc if FUSED.search(k)]:
    desc.pop(k)

parts = sorted(glob.glob(os.path.join(DST, "quant_model_weights-*of*.safetensors")))
present = set()
for p in parts:
    with safe_open(p, framework="pt") as f:
        present |= set(f.keys())

base_present = set()
for k in present:
    base_present.add(re.sub(r"\.weight_(scale|offset)$", ".weight", k))
# desc may still contain stale FLOAT entries whose tensors are not in parts -> drop them
for k in [k for k in desc if k not in ("group_size", "metadata")]:
    if k not in present and k not in base_present:
        desc.pop(k)

src_index = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
missing = [k for k in src_index if k not in present and k not in base_present and not FUSED.search(k)]
print(f"parts={len(parts)} present={len(present)} source={len(src_index)} missing={len(missing)}")
pfx = {}
for k in missing:
    p = ".".join(k.split(".")[:3])
    pfx[p] = pfx.get(p, 0) + 1
print("missing by prefix:", dict(sorted(pfx.items())[:10]))

new_parts = []
if missing:
    est = sum(os.path.getsize(os.path.join(SRC, src_index[k])) for k in missing)
    need = max(1, -(-est // (4 * 1024 ** 3)))
    total = len(parts) + int(need)
    for i, p in enumerate(parts, start=1):
        new = os.path.join(DST, f"quant_model_weights-{i:05d}-of-{total:05d}.safetensors")
        if os.path.abspath(new) != os.path.abspath(p):
            os.rename(p, new)
    newname = f"quant_model_weights-{total:05d}-of-{total:05d}.safetensors"
    shards = {}
    buf, buf_bytes = {}, 0
    LIMIT = 4 * 1024 ** 3
    n_part = total
    for k in missing:
        fn = src_index[k]
        if fn not in shards:
            shards[fn] = safe_open(os.path.join(SRC, fn), framework="pt", device="cpu")
        t = shards[fn].get_tensor(k).contiguous()
        if buf and buf_bytes + t.numel() * t.element_size() > LIMIT:
            name = f"quant_model_weights-{n_part:05d}-of-{total:05d}.safetensors"
            save_file(buf, os.path.join(DST, name), metadata={"format": "pt"})
            new_parts.append((name, len(buf)))
            n_part += 1
            buf, buf_bytes = {}, 0
        buf[k] = t
        buf_bytes += t.numel() * t.element_size()
        desc[k] = "FLOAT"
    if buf:
        name = f"quant_model_weights-{n_part:05d}-of-{total:05d}.safetensors"
        save_file(buf, os.path.join(DST, name), metadata={"format": "pt"})
        new_parts.append((name, len(buf)))
    print("wrote extra parts:", new_parts)

# rebuild index from real files
parts = sorted(glob.glob(os.path.join(DST, "quant_model_weights-*of*.safetensors")))
wm = {}
total_bytes = 0
for p in parts:
    with safe_open(p, framework="pt") as f:
        for k in f.keys():
            assert k not in wm, f"duplicate key {k}"
            wm[k] = os.path.basename(p)
    total_bytes += os.path.getsize(p)
json.dump({"metadata": {"total_size": total_bytes}, "weight_map": wm},
          open(IDX, "w"), indent=2, ensure_ascii=False)
json.dump(desc, open(DESC, "w"), indent=2, ensure_ascii=False)

still = [k for k in src_index if k not in wm]
print("tensors:", len(wm), "| desc:", len(desc), "| total GB: %.1f" % (total_bytes / 1e9))
print("fused-expert keys left in output:", sum(1 for k in wm if FUSED.search(k)))
print("source keys absent from output (expected: fused experts only):", len(still),
      sorted({re.sub(r"layers\.\d+", "layers.N", k) for k in still})[:5])
cnt = {}
for v in desc.values():
    if isinstance(v, str):
        cnt[v] = cnt.get(v, 0) + 1
print("desc types:", cnt)
