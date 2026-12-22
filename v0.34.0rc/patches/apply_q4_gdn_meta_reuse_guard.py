#!/usr/bin/env python3
"""Round-13 G-A: re-enable GDN leader/follower metadata reuse (3 builds -> 1 build + 2 update_block_table).

Root cause: `_partition_gdn_groups()` returns (attn_groups, []) if ANY builder (incl. QSA) has
`prepare_step_metadata`; Qwen4 `AscendQSAMetadataBuilder.prepare_step_metadata` is callable, so
GDN followers are always disabled -> 3 full `AscendGDNHostMetadataBuilder.build`/step.
Fix: only a *GDN* builder's prepare_step_metadata hook should disable reuse (QSA hook is
decode no-op and does not read GDN metadata; followers are applied after build_attn_metadata).

Target: /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_states/mamba_hybrid.py
Usage: apply_q4_gdn_meta_reuse_guard.py [--apply|--status|--revert] [--root <dir containing worker/v2/...>]
"""
import argparse, ast, hashlib, os, shutil, sys

DEFAULT_ROOT = "/vllm-workspace/vllm-ascend/vllm_ascend"
REL = "worker/v2/model_states/mamba_hybrid.py"
OLD = '''            # These hooks run inside the common build and need the complete layer map.
            if callable(getattr(builder, "prepare_step_metadata", None)):
                return attn_groups, []
'''
NEW = '''            # These hooks run inside the common build and need the complete layer map.
            # [q4-gdn-reuse-guard] only a GDN builder hook blocks GDN follower reuse;
            # QSA/PLE prepare_step_metadata hooks read only their own layers (QSA decode no-op).
            if isinstance(builder, AscendGDNAttentionMetadataBuilder) and callable(
                getattr(builder, "prepare_step_metadata", None)
            ):
                return attn_groups, []
'''
OLD_RET = "    return build_groups, followers\n"
NEW_RET = '''    if followers and not getattr(_partition_gdn_groups, "_q4_gr_logged", False):
        _partition_gdn_groups._q4_gr_logged = True
        print("[q4-gdn-reuse-guard] followers=%d build_groups=%d" % (
            len(followers), sum(len(g) for g in build_groups)), flush=True)
    return build_groups, followers
'''
BACKUP_SUFFIX = ".orig_q4gdnguard"

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def paths(root):
    src = os.path.join(root, REL)
    return src, src + BACKUP_SUFFIX

def check_ast(path):
    ast.parse(open(path, "rb").read())
    compile(open(path, "rb").read(), path, "exec")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--root", default=os.environ.get("Q4_GUARD_ROOT", DEFAULT_ROOT))
    a = ap.parse_args()
    src, bak = paths(a.root)
    if not os.path.isfile(src):
        print("[q4-gdn-reuse-guard] target missing: " + src); sys.exit(2)
    body = open(src, "rb").read().decode()
    patched = "[q4-gdn-reuse-guard]" in body
    if a.status:
        print("[q4-gdn-reuse-guard] file=%s sha=%s bak=%s patched=%s" % (src, sha(src)[:16], os.path.exists(bak), patched))
        print("[q4-gdn-reuse-guard] status: %s" % ("applied=True" if patched else "applied=False"))
        sys.exit(0 if patched else 1)
    if a.apply:
        if patched:
            print("[q4-gdn-reuse-guard] already applied"); sys.exit(0)
        if OLD not in body:
            print("[q4-gdn-reuse-guard] anchor not found; refuse"); sys.exit(3)
        new_body = body.replace(OLD, NEW, 1)
        if new_body.count(OLD_RET) != 1:
            print("[q4-gdn-reuse-guard] return anchor count=%d; refuse" % new_body.count(OLD_RET)); sys.exit(7)
        new_body = new_body.replace(OLD_RET, NEW_RET, 1)
        check_ast_body(new_body, src)
        if os.path.exists(bak):
            if sha(bak) != sha(src):
                print("[q4-gdn-reuse-guard] stale backup differs from current; refuse"); sys.exit(4)
        else:
            shutil.copy2(src, bak)
        tmp = src + ".q4guard.tmp"
        open(tmp, "w").write(new_body)
        check_ast(tmp)
        os.replace(tmp, src)
        print("[q4-gdn-reuse-guard] applied: %s -> %s (backup %s)" % (sha(bak)[:16], sha(src)[:16], os.path.basename(bak)))
        sys.exit(0)
    if a.revert:
        if "[q4-gdn-reuse-guard]" not in body:
            if os.path.exists(bak):
                shutil.copy2(bak, src); os.remove(bak)
                print("[q4-gdn-reuse-guard] source clean, restored backup: sha=%s" % sha(src)[:16]); sys.exit(0)
            print("[q4-gdn-reuse-guard] not applied and no backup; nothing to do"); sys.exit(0)
        if not os.path.exists(bak):
            print("[q4-gdn-reuse-guard] backup missing; refuse"); sys.exit(5)
        if sha(bak) != sha(src):
            # verify current is exactly NEW-applied version of backup
            if NEW not in body or NEW_RET not in body or OLD not in open(bak, "rb").read().decode():
                print("[q4-gdn-reuse-guard] current/backup mismatch; refuse"); sys.exit(6)
        shutil.copy2(bak, src); os.remove(bak)
        check_ast(src)
        print("[q4-gdn-reuse-guard] reverted: sha=%s" % sha(src)[:16])
        sys.exit(0)

def check_ast_body(b, name):
    ast.parse(b)
    compile(b, name, "exec")

if __name__ == "__main__":
    main()
