#!/bin/bash
# Register the Qwen4 msmodelslim model-adapter plugin inside the q4quant container.
set -euo pipefail
SP=/usr/local/python3.12.16/lib/python3.12/site-packages
mkdir -p "$SP/q4_mslim_plugin" "$SP/q4_mslim_plugin-0.1.0.dist-info"
cp /workspace/deploy/q4plugin/*.py "$SP/q4_mslim_plugin/"
touch "$SP/q4_mslim_plugin/__init__.py"
cat > "$SP/q4_mslim_plugin-0.1.0.dist-info/METADATA" <<'EOF'
Metadata-Version: 2.1
Name: q4-mslim-plugin
Version: 0.1.0
Summary: msmodelslim model adapter for Qwen4-35B-A3B (Qwen4Exp arch)
EOF
cat > "$SP/q4_mslim_plugin-0.1.0.dist-info/WHEEL" <<'EOF'
Wheel-Version: 1.0
Generator: manual
Root-Is-Purelib: true
Tag: py3-none-any
EOF
cat > "$SP/q4_mslim_plugin-0.1.0.dist-info/entry_points.txt" <<'EOF'
[msmodelslim.model_adapter.plugins]
Qwen4-35B-A3B = q4_mslim_plugin.qwen4_adapter:Qwen4ModelAdapter
Qwen4ExpForConditionalGeneration = q4_mslim_plugin.qwen4_adapter:Qwen4ModelAdapter
EOF
echo "q4_mslim_plugin" > "$SP/q4_mslim_plugin-0.1.0.dist-info/top_level.txt"
cat > "$SP/q4_mslim_plugin-0.1.0.dist-info/RECORD" <<'EOF'
q4_mslim_plugin/__init__.py,,
q4_mslim_plugin/qwen4_adapter.py,,
q4-mslim-plugin-0.1.0.dist-info/METADATA,,
EOF
python3 - <<'EOF'
from importlib.metadata import entry_points
eps = entry_points().select(group="msmodelslim.model_adapter.plugins")
names = [e.name for e in eps if "Qwen4" in e.name]
print("registered Qwen4 adapters:", names)
assert names, "plugin registration failed"
EOF
