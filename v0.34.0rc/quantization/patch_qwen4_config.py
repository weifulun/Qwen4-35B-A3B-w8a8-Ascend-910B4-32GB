#!/usr/bin/env python3
"""Alias Qwen4-35B-A3B config to the Qwen4Exp (Qwen3.8-Flash-Next) family.

transformers 5.19 in vllm-ascend v0.32.0rc1-pgo ships Qwen4ExpConfig but NOT
Qwen4MoeConfig, and vllm/vllm-ascend registries only know Qwen4Exp*.
Rewriting the three model_type strings makes the checkpoint load through the
already-supported Qwen4Exp implementation without touching any code
(the same trick upstream PR #71659 uses in reverse).
"""
import json
import shutil
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/data/models/Qwen4-35B-A3B/config.json"
src = path + ".orig"
if not shutil.os.path.exists(src):
    shutil.copy2(path, src)

cfg = json.load(open(src))

assert cfg["architectures"] == ["Qwen4MoeForConditionalGeneration"], cfg["architectures"]
cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["model_type"] = "qwen4_exp"
cfg["text_config"]["model_type"] = "qwen4_exp_text"
cfg["vision_config"]["model_type"] = "qwen4_exp"

json.dump(cfg, open(path, "w"), indent=2, ensure_ascii=False)

print("patched:", path)
print("  architectures:", cfg["architectures"])
print("  model_type:", cfg["model_type"])
print("  text_config.model_type:", cfg["text_config"]["model_type"])
print("  vision_config.model_type:", cfg["vision_config"]["model_type"])
print("  layers:", cfg["text_config"]["num_hidden_layers"],
      "hidden:", cfg["text_config"]["hidden_size"],
      "experts:", cfg["text_config"]["num_experts"],
      "hc_lowrank:", cfg["text_config"]["hc_lowrank"],
      "max_pos:", cfg["text_config"]["max_position_embeddings"])
