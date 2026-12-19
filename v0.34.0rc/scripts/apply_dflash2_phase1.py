#!/usr/bin/env python3
"""DFlash2 Phase-1 arm: apply the DVA repo's Qwen4 v0.34 source patches (subset)
on top of the opt108 final stack, in the required order DVA patches -> fusion C3.

Repo: ShabbyWhineYear/qwen4-ascend-dva-kv @ 1df3094b6993 (2026-12-18)
Patch engine: repo scripts/apply_qwen4_opt_patches.py (vendored/adjacent copy).
This wrapper adds: per-file backup/manifest, --revert/--status, C3 save/restore
ordering, op selection, syntax checks and the Phase-1 env/CLI flag reminder.

Why the ordering: C3 rewrites model.py's
`self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)` into
`torch.ops.vllm.q4_mtp_hidden_copy(...)`, which is the one anchor the DVA
vllm#72364 aux patch cannot match. Reverting C3 -> DVA patch -> re-applying C3
is clean (verified on the 109 source snapshot; see REPORT.md §3).

PHASE-1 SCOPE (default --ops phase1):
  model_config, speculative_overrides, aux (vllm#72364 block_input),
  cache_config (#22253 draft SlidingWindowSpec classification),
  platform_fa3 (#22253 Qwen4 FA3 routing), dflash2_score_edges (#25956),
  layernorm (native npu_add_rms_norm), ring_lcm, cow
  -- NOT included by default: qsa_gate (#24887; P1b restore overwrites qsa.py
  at every boot), recoverssm_registry/model/guard/dual_track/cube_wy (only for
  --use-replayssm; not in the 200 tok/s main line). Use --ops all for all 15.
  The 5x DraftSWA pool decoupling lives in qsa_dva_plugin.py (enabled only when
  QWEN4_QSA_DVA_OFFLOAD=1); Phase-1 runs with DVA OFF and therefore still uses
  cache_config's per-block draft charge, hence MAX_MODEL_LEN=32768 for the
  first arm. DVA/DraftSWA pooling is a Phase-2 item.

Do NOT run on 108/109 without a coordinated window.

Usage:
  Q4_WS=/vllm-workspace python3 apply_dflash2_phase1.py --apply
  ... --status
  ... --revert
  Q4_WS=/path/to/copy ... --apply   # offline self-test
Env:
  Q4_WS              source root (default /vllm-workspace)
  Q4_C3_SCRIPT       fusion apply_c3_mtp_hidden_copy.py path
                     (default search: /workspace/deploy/..., <script_dir>/../node109/...)
  DVA_PATCH_SCRIPT   repo apply_qwen4_opt_patches.py path
                     (default search: <script_dir>/repo/qwen4-ascend-dva-kv-main/scripts/...,
                      <script_dir>/apply_qwen4_opt_patches.py)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.environ.get("Q4_WS", "/vllm-workspace"))
MANIFEST_DIR = os.path.join(WS, ".q4_dflash2_phase1")
MANIFEST = os.path.join(MANIFEST_DIR, "state.json")

# All files touched by any of the 15 patch functions (repo apply_qwen4_opt_patches.py).
TARGETS = [
    "vllm/vllm/model_executor/models/config.py",
    "vllm/vllm/config/speculative.py",
    "vllm/vllm/models/qwen4_exp/amd/model.py",
    "vllm/vllm/platforms/interface.py",
    "vllm/vllm/v1/core/kv_cache_utils.py",
    "vllm/vllm/v1/core/kv_cache_manager.py",
    "vllm/vllm/v1/attention/backends/mamba_attn.py",
    "vllm-ascend/vllm_ascend/models/qwen4_exp/cache_config.py",
    "vllm-ascend/vllm_ascend/models/qwen4_exp/model.py",
    "vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py",
    "vllm-ascend/vllm_ascend/models/qwen_gdn_recoverssm.py",
    "vllm-ascend/vllm_ascend/models/qwen3_dflash2.py",
    "vllm-ascend/vllm_ascend/platform.py",
    "vllm-ascend/vllm_ascend/ops/layernorm.py",
    "vllm-ascend/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py",
    "vllm-ascend/vllm_ascend/worker/v2/model_states/mamba_hybrid.py",
    "vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/gate.py",  # created by qsa_gate op
]

C3_BAK_REL = "vllm/vllm/models/qwen4_exp/amd/model.py.orig_c3"

OPS_ALL = [
    "model_config", "speculative_overrides", "aux", "cache_config", "platform_fa3",
    "dflash2_score_edges", "qsa_gate", "ring_lcm", "cow", "layernorm",
    "recoverssm_registry", "recoverssm_model", "replayssm_guard", "dual_track", "cube_wy",
]
OPS_PHASE1 = [
    "model_config", "speculative_overrides", "aux", "cache_config", "platform_fa3",
    "dflash2_score_edges", "ring_lcm", "cow", "layernorm",
]
FUNC_BY_OP = {
    "model_config": "patch_vllm_model_config",
    "speculative_overrides": "patch_vllm_speculative_overrides",
    "aux": "patch_vllm_qwen4_exp_amd_model",
    "cache_config": "patch_ascend_cache_config",
    "platform_fa3": "patch_ascend_platform_fa3",
    "dflash2_score_edges": "patch_ascend_dflash2_score_edges",
    "qsa_gate": "patch_ascend_triton_qsa_gate",
    "ring_lcm": "patch_vllm_hybrid_qsa_ring_alignment",
    "cow": "patch_vllm_cow_copy_group_id",
    "layernorm": "patch_ascend_layernorm_native_add_rms_norm",
    "recoverssm_registry": "patch_ascend_qwen_gdn_recoverssm",
    "recoverssm_model": "patch_ascend_qwen4_exp_model_recoverssm",
    "replayssm_guard": "patch_vllm_mamba_attn_replayssm_guard",
    "dual_track": "patch_ascend_mamba_hybrid_dual_track",
    "cube_wy": "patch_ascend_gdn_recoverssm_cube_wy",
}
PHASE1_FLAGS = """# DFlash2 Phase-1 env (model.env draft; source patches must already be applied)
MAX_MODEL_LEN=32768
EXTRA_ARGS='--speculative-config {"method":"dflash","model":"/workspace/Qwen4-Dflash2","num_speculative_tokens":7,"enforce_eager":false}'
# start.sh before `exec vllm serve`:
#   export QWEN4_QSA_DVA_OFFLOAD=0     # DVA plugin not installed/active; keep fusion C7/C15/C19
# keep: --compilation-config FULL_AND_PIECEWISE + max_prefill_cudagraph_capture_tokens=4096,
#       --enable-prefix-caching, --async-scheduling, spec target unchanged (MTP fallback in env backup)
# after restart: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache
"""


def die(msg, code=2):
    print("[phase1] ERROR:", msg)
    raise SystemExit(code)


def find_patch_script(explicit=None):
    cands = []
    if explicit:
        cands.append(explicit)
    envp = os.environ.get("DVA_PATCH_SCRIPT")
    if envp:
        cands.append(envp)
    cands += [
        os.path.join(HERE, "apply_qwen4_opt_patches.py"),
        os.path.join(HERE, "repo", "qwen4-ascend-dva-kv-main", "scripts", "apply_qwen4_opt_patches.py"),
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    die("repo apply_qwen4_opt_patches.py not found; pass --patch-script or copy it next to this script")


def find_c3_script(explicit=None):
    cands = []
    if explicit:
        cands.append(explicit)
    envp = os.environ.get("Q4_C3_SCRIPT")
    if envp:
        cands.append(envp)
    cands += [
        "/workspace/deploy/apply_c3_mtp_hidden_copy.py",
        os.path.join(HERE, "..", "node109", "apply_c3_mtp_hidden_copy.py"),
        os.path.join(HERE, "apply_c3_mtp_hidden_copy.py"),
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None


def load_patch_module(patch_script):
    src = open(patch_script, "r", encoding="utf-8").read()
    vllm_root = os.path.join(WS, "vllm").replace("\\", "/")
    asc_root = os.path.join(WS, "vllm-ascend").replace("\\", "/")
    src = src.replace(
        'VLLM_ROOT = _find_pkg_parent("vllm", "/vllm-workspace/vllm")',
        'VLLM_ROOT = Path(%r)' % vllm_root,
    )
    src = src.replace(
        'ASCEND_ROOT = _find_pkg_parent("vllm_ascend", "/vllm-workspace/vllm-ascend")',
        'ASCEND_ROOT = Path(%r)' % asc_root,
    )
    ns = {"__name__": "qwen4_dva_patches", "__file__": patch_script}
    try:
        exec(compile(src, patch_script, "exec"), ns)
    except Exception as e:
        die("failed to load %s: %s" % (patch_script, e))
    return ns


def parse_ops(spec):
    if spec in (None, "", "phase1"):
        ops = list(OPS_PHASE1)
    elif spec == "all":
        ops = list(OPS_ALL)
    else:
        ops = [x.strip() for x in spec.split(",") if x.strip()]
        bad = [x for x in ops if x not in FUNC_BY_OP]
        if bad:
            die("unknown ops %s; valid: %s" % (bad, ",".join(OPS_ALL)))
    return ops


def run_c3(c3_script, action, ws_for_c3=None):
    if not c3_script:
        return None
    env = dict(os.environ)
    env["Q4_VLLM_WS"] = ws_for_c3 or WS
    p = subprocess.run([sys.executable, c3_script, "--" + action], env=env,
                       capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    if out:
        print("[phase1][C3] " + out.replace("\n", " | "))
    return p.returncode


def syntax_check_files(files, missing_ok=False):
    bad = []
    for rel in files:
        path = os.path.join(WS, rel)
        if not os.path.isfile(path):
            if missing_ok:
                continue
            bad.append((rel, "missing"))
            continue
        try:
            ast.parse(open(path, "r", encoding="utf-8").read())
        except SyntaxError as e:
            bad.append((rel, "line %s: %s" % (e.lineno, e.msg)))
    return bad


def apply(args):
    patch_script = find_patch_script(args.patch_script)
    c3_script = find_c3_script(args.c3_script)
    ops = parse_ops(args.ops)
    if os.path.exists(MANIFEST):
        die("already applied (manifest %s exists); use --status/--revert first" % MANIFEST)
    if not os.path.isdir(os.path.join(WS, "vllm")) or not os.path.isdir(os.path.join(WS, "vllm-ascend")):
        die("WS=%s is not a vllm/vllm-ascend workspace" % WS)
    print("[phase1] WS=%s" % WS)
    print("[phase1] patch_script=%s" % patch_script)
    print("[phase1] c3_script=%s" % c3_script)
    print("[phase1] ops(%d)=%s" % (len(ops), ",".join(ops)))

    # 1. Snapshot every target BEFORE touching C3 so --revert restores the exact entry state.
    os.makedirs(MANIFEST_DIR, exist_ok=False)
    backed = []
    created = []
    for rel in TARGETS:
        if rel.endswith("qwen4_exp/gate.py") and "qsa_gate" not in ops:
            continue  # only created by the qsa_gate op
        path = os.path.join(WS, rel)
        if os.path.isfile(path):
            dst = os.path.join(MANIFEST_DIR, "orig", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)
            backed.append(rel)
        else:
            created.append(rel)
    c3_bak_path = os.path.join(WS, C3_BAK_REL)
    c3_bak_orig = None
    if os.path.isfile(c3_bak_path):
        c3_bak_orig = os.path.join(MANIFEST_DIR, "orig", C3_BAK_REL)
        os.makedirs(os.path.dirname(c3_bak_orig), exist_ok=True)
        shutil.copy2(c3_bak_path, c3_bak_orig)
    c3_state = None
    if c3_script:
        c3_state = run_c3(c3_script, "status")
        if c3_state != 0:
            # status returns 1 for not-applied/unpatched; that is fine
            c3_state = "not-applied"
        else:
            c3_state = "applied"
    state = {
        "ws": WS, "ops": ops, "backed_up": backed, "created": created,
        "c3_script": c3_script, "c3_state": c3_state, "time": time.strftime("%F %T"),
        "patch_script": patch_script, "c3_bak_orig": c3_bak_orig,
    }
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    with open(os.path.join(MANIFEST_DIR, "phase1_flags.txt"), "w", encoding="utf-8") as f:
        f.write(PHASE1_FLAGS)

    def rollback(reason):
        print("[phase1] ROLLBACK:", reason)
        for rel in backed:
            src = os.path.join(MANIFEST_DIR, "orig", rel)
            dst = os.path.join(WS, rel)
            if os.path.isfile(src):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
        for rel in created:
            dst = os.path.join(WS, rel)
            if os.path.isfile(dst):
                os.remove(dst)
        if c3_bak_orig is None:
            p = os.path.join(WS, C3_BAK_REL)
            if os.path.isfile(p):
                os.remove(p)
        else:
            shutil.copy2(c3_bak_orig, os.path.join(WS, C3_BAK_REL))
        shutil.rmtree(MANIFEST_DIR, ignore_errors=True)
        raise SystemExit(2)

    # 2. Revert C3 if it is currently applied (DVA aux anchor requires the pristine block).
    if c3_script and c3_state == "applied":
        rc = run_c3(c3_script, "revert")
        if rc != 0:
            rollback("C3 --revert failed (rc=%s)" % rc)

    # 3. Apply selected DVA source patches.
    ns = load_patch_module(patch_script)
    for op in ops:
        fn_name = FUNC_BY_OP[op]
        fn = ns.get(fn_name)
        if fn is None:
            rollback("patch function %s missing in %s" % (fn_name, patch_script))
        try:
            fn()
        except Exception as e:
            rollback("op %s failed: %s: %s" % (op, type(e).__name__, e))

    # 4. Re-apply C3 after DVA (order DVA -> C3).
    if c3_script:
        # C3's apply() restores `model.py.orig_c3` over model.py before patching.
        # With DVA patches now present, that backup must describe the DVA-patched
        # (C3-less) model.py, otherwise C3 would wipe the vllm#72364 aux patch.
        model_py = os.path.join(WS, "vllm", "vllm", "models", "qwen4_exp", "amd", "model.py")
        c3_bak_path = os.path.join(WS, C3_BAK_REL)
        if os.path.isfile(model_py):
            shutil.copy2(model_py, c3_bak_path)
        rc = run_c3(c3_script, "apply")
        if rc != 0:
            rollback("C3 --apply after DVA failed (rc=%s)" % rc)
    else:
        print("[phase1] WARNING: C3 script not found; if C3 was applied before, it was reverted and NOT re-applied!")
        print("[phase1]          set Q4_C3_SCRIPT/--c3-script and re-apply, or restore model.py from manifest originals.")

    bad = syntax_check_files(TARGETS, missing_ok=True)
    if bad:
        rollback("syntax check failed after apply: %s" % bad)

    # 5. Status/markers.
    markers = {
        "aux(_resolve_aux_hidden_state_source)": "_resolve_aux_hidden_state_source",
        "platform(qwen4_exp in FA3 targets)": '"Qwen4ExpForCausalLM"',
        "cache_config(SlidingWindowSpec)": "SlidingWindowSpec",
        "layernorm(native npu_add_rms_norm)": "torch_npu.npu_add_rms_norm(x, residual, self.weight",
    }
    for label, needle in markers.items():
        hits = 0
        for rel in TARGETS:
            p = os.path.join(WS, rel)
            if os.path.isfile(p):
                hits += open(p, "r", encoding="utf-8", errors="ignore").read().count(needle)
        print("[phase1] marker %-42s hits=%d" % (label, hits))
    print("[phase1] APPLIED ops=%s ; backups/manifest=%s" % (",".join(ops), MANIFEST_DIR))
    print("[phase1] flags to use (also in phase1_flags.txt):")
    print(PHASE1_FLAGS)
    print("[phase1] next: clear /data/qwen4-034-deploy/cache/vllm/torch_compile_cache, restart container, health, AL probe (>=4.0), step (<=29.5ms target).")


def status(args):
    if not os.path.exists(MANIFEST):
        print("[phase1] NOT APPLIED (no manifest at %s)" % MANIFEST)
        c3 = find_c3_script(getattr(args, "c3_script", None))
        if c3:
            run_c3(c3, "status")
        return 1
    st = json.load(open(MANIFEST, "r", encoding="utf-8"))
    print("[phase1] APPLIED ws=%s ops=%s time=%s" % (st.get("ws"), ",".join(st.get("ops", [])), st.get("time")))
    print("[phase1] backed_up=%d created=%s c3_state=%s" % (len(st.get("backed_up", [])), st.get("created"), st.get("c3_state")))
    bad = syntax_check_files(TARGETS, missing_ok=True)
    print("[phase1] syntax: %s" % ("OK" if not bad else bad))
    print("[phase1] markers:")
    for label, needle in {
        "aux": "_resolve_aux_hidden_state_source",
        "platform_qwen4_fa3": '"Qwen4ExpForCausalLM"',
        "cache_draft_swa": "SlidingWindowSpec",
        "layernorm_native": "torch_npu.npu_add_rms_norm(x, residual, self.weight",
    }.items():
        hits = 0
        for rel in TARGETS:
            p = os.path.join(WS, rel)
            if os.path.isfile(p):
                hits += open(p, "r", encoding="utf-8", errors="ignore").read().count(needle)
        print("  %-22s hits=%d" % (label, hits))
    c3 = find_c3_script(getattr(args, "c3_script", None))
    if c3:
        run_c3(c3, "status")
    return 0


def revert(args):
    if not os.path.exists(MANIFEST):
        print("[phase1] nothing to revert (no manifest)")
        return 1
    st = json.load(open(MANIFEST, "r", encoding="utf-8"))
    ws_st = os.path.abspath(st.get("ws", WS))
    if ws_st != WS:
        print("[phase1] WARNING: manifest ws=%s differs from current WS=%s; using manifest ws" % (ws_st, WS))
    for rel in st.get("backed_up", []):
        src = os.path.join(MANIFEST_DIR, "orig", rel)
        dst = os.path.join(ws_st, rel)
        if not os.path.isfile(src):
            die("backup missing for %s" % rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    for rel in st.get("created", []):
        dst = os.path.join(ws_st, rel)
        if os.path.isfile(dst):
            os.remove(dst)
    c3_bak_path = os.path.join(ws_st, C3_BAK_REL)
    c3_bak_orig = st.get("c3_bak_orig")
    if c3_bak_orig:
        src = os.path.normpath(c3_bak_orig)
        if os.path.isfile(src):
            shutil.copy2(src, c3_bak_path)
    elif os.path.isfile(c3_bak_path):
        os.remove(c3_bak_path)
    shutil.rmtree(MANIFEST_DIR, ignore_errors=True)
    print("[phase1] REVERTED %d backed-up files, removed %d created files; manifest deleted." % (
        len(st.get("backed_up", [])), len(st.get("created", []))))
    c3 = find_c3_script(getattr(args, "c3_script", None))
    if c3:
        run_c3(c3, "status")
    return 0


def main():
    ap = argparse.ArgumentParser(description="DFlash2 Phase-1 source-patch orchestrator (do not run on 108/109 without window)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--ops", default="phase1", help="phase1 (default) | all | comma list; list with --list-ops")
    ap.add_argument("--list-ops", action="store_true")
    ap.add_argument("--patch-script", default=None, help="path to repo apply_qwen4_opt_patches.py")
    ap.add_argument("--c3-script", default=None, help="path to fusion apply_c3_mtp_hidden_copy.py")
    args = ap.parse_args()
    if args.list_ops:
        print("all ops:", ",".join(OPS_ALL))
        print("phase1 ops:", ",".join(OPS_PHASE1))
        return 0
    if args.revert:
        return revert(args)
    if args.apply:
        return apply(args)
    return status(args)


if __name__ == "__main__":
    raise SystemExit(main())
