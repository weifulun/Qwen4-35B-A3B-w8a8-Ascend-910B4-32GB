# -*- coding: utf-8 -*-
"""Normalise quant_model_weights part file names to -%05d-of-%05d and rebuild the index."""
import glob, json, os, re
from safetensors import safe_open

DST = "/workspace/models/Qwen4-35B-A3B-w8a8-mtp"
IDX = os.path.join(DST, "quant_model_weights.safetensors.index.json")
parts = glob.glob(os.path.join(DST, "quant_model_weights-*of*.safetensors"))


def key(p):
    m = re.search(r"quant_model_weights-(\d+)-of-(\d+)", os.path.basename(p))
    # order: original saver parts (index 1..10) first, then merge parts (index >= 100)
    idx, total = int(m.group(1)), int(m.group(2))
    return (idx + (0 if total < 100 else 0), idx)


parts = sorted(parts, key=lambda p: re.search(r"-(\d+)-of", os.path.basename(p)).group(1).zfill(6) + os.path.basename(p) * 0)
# explicit deterministic order: saver parts (names 00001..0000x with 'of-00009') then merge parts
saver = [p for p in glob.glob(os.path.join(DST, "quant_model_weights-*of*.safetensors"))
         if len(list(safe_open(p, framework="pt").keys())) >= 2000]
merge = [p for p in glob.glob(os.path.join(DST, "quant_model_weights-*of*.safetensors")) if p not in saver]
saver.sort(key=lambda p: int(re.search(r"-(\d+)-of", os.path.basename(p)).group(1)))
merge.sort(key=lambda p: int(re.search(r"-(\d+)-of", os.path.basename(p)).group(1)))
parts = saver + merge
N = len(parts)
tmp = []
for i, p in enumerate(parts, start=1):
    tmp.append((p, os.path.join(DST, f"__tmp_{i:05d}.safetensors")))
for p, t in tmp:
    os.rename(p, t)
wm = {}
total_bytes = 0
for i, (_, t) in enumerate(tmp, start=1):
    name = f"quant_model_weights-{i:05d}-of-{N:05d}.safetensors"
    os.rename(t, os.path.join(DST, name))
    with safe_open(os.path.join(DST, name), framework="pt") as f:
        for k in f.keys():
            assert k not in wm, "duplicate " + k
            wm[k] = name
    total_bytes += os.path.getsize(os.path.join(DST, name))
json.dump({"metadata": {"total_size": total_bytes}, "weight_map": wm}, open(IDX, "w"),
          indent=2, ensure_ascii=False)
print(f"parts={N} tensors={len(wm)} total={total_bytes/1e9:.1f}GB")
print("first:", os.path.basename(saver[0]) if saver else None, "last:", f"quant_model_weights-{N:05d}-of-{N:05d}.safetensors")
