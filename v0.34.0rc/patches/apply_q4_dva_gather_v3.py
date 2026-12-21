#!/usr/bin/env python3
"""opt2 cannop-dva: Qwen4 DVA gather-decode-v2 scalar-filter removal (kernel-only).

Change (single-variable; no plugin / API / env / start.sh change):
  * QsaDvaKvGatherDecodeV2Kernel::Process(): replace the O(groupsCap=512)
    scalar filter+compaction loop
        validCnt=0; for c in 0..groupsCap-1: g=idxIn[c]; if 0<=g<maxFullGroup: validG[validCnt++]=g
    with O(1)
        validCnt = min(maxFullGroup, groupsCap)
    and feed ProcessRowGroupsPipelined the compact-index row directly (gSrc = idxIn).
    Rationale: pack_qsa_group_indices_npu emits an ascending valid prefix of
    complete_groups = min((pos+1)//4, seqlen//4, block_topk) and -1 afterwards;
    the plugin's _prepare_gbsa already uses counts=min(visible//4, max_groups),
    i.e. the same validCnt.  A one-element defensive guard (idxIn[validCnt-1])
    falls back to the original scan+compaction if the prefix is ever truncated,
    so any input stays bit-identical to baseline.  All kernel outputs (scratch
    K/V, sparse_idx, sparse_count, visible_lens) are bit-identical; idxOut
    writes are kept.

Files touched (inside container writable layer):
  /opt/qsa_dva/csrc/qsa_dva_kernels.cpp
  /opt/qsa_dva/prebuilt/ascend910b4/qsa_dva_ops.cpython-312-aarch64-linux-gnu.so (rebuilt)

Backups: /opt/qsa_dva/backup_cannop_dva/ and /workspace/deploy/cannop_dva_backup/
Restart note: after --apply or --revert, infra2 runs:
  rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8
  (container must NOT be recreated; /opt/qsa_dva lives in the container writable layer)

Usage: python3 apply_q4_dva_gather_v3.py [--apply|--revert|--status]
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

TAG = "cannop-dva-gather-v3"
ROOT = os.environ.get("Q4_DVA_ROOT", "/opt/qsa_dva")
SRC = os.path.join(ROOT, "csrc", "qsa_dva_kernels.cpp")
SO_GLOB = os.path.join(ROOT, "prebuilt", "ascend910b4", "qsa_dva_ops*.so")
PLUGIN = os.path.join(ROOT, "qsa_dva_plugin.py")
BUILD_SH = os.path.join(ROOT, "scripts", "build_kernels.sh")
BAK_DIR = os.path.join(ROOT, "backup_cannop_dva")
WS_BAK = os.environ.get("Q4_DVA_WS_BAK", "/workspace/deploy/cannop_dva_backup")
STATUS_JSON = os.path.join(BAK_DIR, "status.json")
SKIP_BUILD = os.environ.get("Q4_DVA_SKIP_BUILD", "0") == "1"

ORIG_SRC_SHA = "8f1d7310237e428ba793724f687f4d4028512e8a2cca93f578c1c6cb1b9dc4fe"
NEW_SRC_SHA = "7d94672fa220684161719c86b380e0d9c9cd79527a3a8529dcfe15925f78b072"
MARKER = "opt2-cannop-dva: valid group IDs are an ascending valid prefix"

OLD_SIG = """    QSA_KERNEL_INLINE void ProcessRowGroupsPipelined(
        AscendC::LocalTensor<int32_t> &validG,
        AscendC::LocalTensor<int32_t> &btLocal,"""
NEW_SIG = """    QSA_KERNEL_INLINE void ProcessRowGroupsPipelined(
        AscendC::LocalTensor<int32_t> &gSrc,
        AscendC::LocalTensor<int32_t> &btLocal,"""

OLD_FILTER = """            uint32_t validCnt = 0;
            for (uint32_t c = 0; c < groupsCap_; ++c) {
                int32_t g = idxIn.GetValue(c);
                if (g >= 0 && g < maxFullGroup) {
                    validG.SetValue(validCnt++, g);
                }
            }
"""
NEW_FILTER = """            // opt2-cannop-dva: valid group IDs are an ascending valid prefix of
            // complete_groups = min(visible/4, groupsCap) (pack_qsa_group_indices_npu).
            uint32_t validCnt = (static_cast<uint32_t>(maxFullGroup) < groupsCap_)
                ? static_cast<uint32_t>(maxFullGroup) : groupsCap_;
            // Defensive: if the prefix is truncated (last entry -1/out of range), fall back to the
            // original O(groupsCap) scan+compaction so outputs stay bit-identical for any input.
            bool prefixOk = true;
            if (validCnt > 0U) {
                int32_t gLast = idxIn.GetValue(validCnt - 1U);
                prefixOk = (gLast >= 0 && gLast < maxFullGroup);
            }
            AscendC::LocalTensor<int32_t> gSrc = idxIn;
            if (!prefixOk) {
                validCnt = 0U;
                for (uint32_t c = 0; c < groupsCap_; ++c) {
                    int32_t g = idxIn.GetValue(c);
                    if (g >= 0 && g < maxFullGroup) {
                        validG.SetValue(validCnt++, g);
                    }
                }
                gSrc = validG;
            }
"""

OLD_CALL = """                ProcessRowGroupsPipelined(
                    validG, btLocal, sc, req, cachedBtCols,"""
NEW_CALL = """                ProcessRowGroupsPipelined(
                    gSrc, btLocal, sc, req, cachedBtCols,"""


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    with open(p, "rb") as f:
        return sha_bytes(f.read())


def rep_once(s, old, new, tag):
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"[{TAG}] patch failed ({tag}): expected 1 match, got {n}")
    return s.replace(old, new)


def patched_source(orig):
    s = rep_once(orig, OLD_SIG, NEW_SIG, "sig")
    if s.count("validG.GetValue(") != 4:
        raise SystemExit(f"[{TAG}] patch failed: validG.GetValue count != 4")
    s = s.replace("validG.GetValue(", "gSrc.GetValue(")
    s = rep_once(s, OLD_FILTER, NEW_FILTER, "filter")
    s = rep_once(s, OLD_CALL, NEW_CALL, "call")
    return s


def find_so():
    m = sorted(glob.glob(SO_GLOB))
    if not m:
        raise SystemExit(f"[{TAG}] no prebuilt so matching {SO_GLOB}")
    return m[0]


def read_status():
    if os.path.isfile(STATUS_JSON):
        try:
            return json.load(open(STATUS_JSON))
        except Exception:
            return {}
    return {}


def write_status(d):
    os.makedirs(BAK_DIR, exist_ok=True)
    with open(STATUS_JSON, "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)


def mirror_copy(src_path, dst_dir):
    try:
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src_path, os.path.join(dst_dir, os.path.basename(src_path)))
    except Exception as e:  # pragma: no cover
        print(f"[{TAG}] WARN mirror copy to {dst_dir} failed: {e}")


def plugin_sha():
    try:
        return sha_file(PLUGIN)
    except OSError:
        return "missing"


def current_state():
    src_sha = sha_file(SRC) if os.path.isfile(SRC) else "missing"
    so = find_so() if glob.glob(SO_GLOB) else None
    so_sha = sha_file(so) if so else "missing"
    st = read_status()
    orig_so = st.get("orig_so_sha")
    if src_sha == NEW_SRC_SHA:
        applied = (orig_so is None) or (so_sha != orig_so)
    else:
        applied = False
    return src_sha, so_sha, applied


def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    src_sha, so_sha, applied = current_state()
    st = read_status()
    so = find_so() if glob.glob(SO_GLOB) else None
    bak_src = os.path.join(BAK_DIR, "qsa_dva_kernels.cpp.orig")
    bak_so = os.path.join(BAK_DIR, "qsa_dva_ops.orig.so")

    if src_sha not in (ORIG_SRC_SHA, NEW_SRC_SHA):
        raise SystemExit(
            f"[{TAG}] REFUSE: current source sha {src_sha} is neither baseline {ORIG_SRC_SHA} "
            f"nor candidate {NEW_SRC_SHA}. Someone changed /opt/qsa_dva/csrc/qsa_dva_kernels.cpp."
        )
    if so is None:
        raise SystemExit(f"[{TAG}] REFUSE: no prebuilt so matching {SO_GLOB}")
    # backups: must exist from original state before the first patch
    if not os.path.isfile(bak_src) or not os.path.isfile(bak_so):
        if src_sha != ORIG_SRC_SHA:
            raise SystemExit(f"[{TAG}] REFUSE: source is patched but baseline backups are missing")
        shutil.copy2(SRC, bak_src)
        shutil.copy2(so, bak_so)
        mirror_copy(bak_src, WS_BAK)
        mirror_copy(bak_so, WS_BAK)
        write_status(dict(orig_src_sha=ORIG_SRC_SHA, orig_so_sha=sha_file(bak_so),
                          plugin_sha=plugin_sha(), ts=time.strftime("%Y-%m-%d %H:%M:%S")))
        st = read_status()
    if sha_file(bak_src) != ORIG_SRC_SHA:
        raise SystemExit(f"[{TAG}] REFUSE: backup src sha mismatch")
    orig_so_sha = sha_file(bak_so)

    if src_sha == NEW_SRC_SHA and so_sha != orig_so_sha:
        print(f"[{TAG}] already applied (src {src_sha[:16]} so {so_sha[:16]})")
        return 0
    if src_sha == ORIG_SRC_SHA:
        orig = open(SRC).read()
        new = patched_source(orig)
        new_sha = sha_bytes(new.encode())
        if new_sha != NEW_SRC_SHA:
            raise SystemExit(f"[{TAG}] REFUSE: patched source sha {new_sha} != expected {NEW_SRC_SHA}")
        with open(SRC, "w") as f:
            f.write(new)
        if sha_file(SRC) != NEW_SRC_SHA:
            raise SystemExit(f"[{TAG}] write check failed")
        print(f"[{TAG}] source patched: {ORIG_SRC_SHA[:16]} -> {NEW_SRC_SHA[:16]}")
    elif src_sha == NEW_SRC_SHA:
        print(f"[{TAG}] source already patched; rebuilding so (so sha == baseline {orig_so_sha[:16]})")

    def rollback_local(msg):
        shutil.copy2(bak_src, SRC)
        shutil.copy2(bak_so, so)
        write_status(dict(applied=False, orig_src_sha=ORIG_SRC_SHA, orig_so_sha=orig_so_sha,
                          plugin_sha=plugin_sha(), restored_src_sha=sha_file(SRC),
                          restored_so_sha=sha_file(so), error=msg,
                          ts=time.strftime("%Y-%m-%d %H:%M:%S")))
        mirror_copy(STATUS_JSON, WS_BAK)
        print(f"[{TAG}] ROLLBACK restored baseline src={ORIG_SRC_SHA[:16]} so={orig_so_sha[:16]}", flush=True)

    if SKIP_BUILD:
        if sha_file(so) == orig_so_sha:
            with open(so, "ab") as f:
                f.write(b"FAKE_REBUILT")
        new_so_sha = sha_file(so)
        print(f"[{TAG}] SKIP_BUILD=1 (fake rebuild); so sha {new_so_sha[:16]}")
    else:
        if not os.path.isfile(BUILD_SH):
            rollback_local("missing build_kernels.sh")
            raise SystemExit(f"[{TAG}] missing {BUILD_SH}")
        print(f"[{TAG}] rebuilding kernels via {BUILD_SH} ascend910b4 (est 1-2 min)...", flush=True)
        t0 = time.time()
        r = subprocess.run(
            ["bash", BUILD_SH, "ascend910b4", os.path.join(ROOT, "prebuilt", "ascend910b4")],
            capture_output=True, text=True, timeout=900,
        )
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
        print(tail, flush=True)
        if r.returncode != 0:
            rollback_local(f"build failed rc={r.returncode}")
            raise SystemExit(f"[{TAG}] build failed rc={r.returncode}; rolled back to baseline")
        so = find_so()
        new_so_sha = sha_file(so)
        if new_so_sha == orig_so_sha:
            rollback_local("rebuild produced identical so sha")
            raise SystemExit(f"[{TAG}] rebuild produced identical so sha {new_so_sha[:16]}; rolled back")
        print(f"[{TAG}] rebuilt so sha {orig_so_sha[:16]} -> {new_so_sha[:16]} ({time.time()-t0:.0f}s)")

    write_status(dict(
        applied=True,
        orig_src_sha=ORIG_SRC_SHA,
        new_src_sha=NEW_SRC_SHA,
        orig_so_sha=orig_so_sha,
        new_so_sha=new_so_sha,
        plugin_sha=plugin_sha(),
        so_path=so,
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
    ))
    mirror_copy(SRC, WS_BAK)
    mirror_copy(STATUS_JSON, WS_BAK)
    print(f"[{TAG}] applied=True src={NEW_SRC_SHA[:16]} so={new_so_sha[:16]} plugin={plugin_sha()[:16]}")
    print(f"[{TAG}] NEXT (infra2/lead): rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache "
          "&& docker restart qwen4-35b-a3b-w8a8")
    return 0


def do_revert():
    bak_src = os.path.join(BAK_DIR, "qsa_dva_kernels.cpp.orig")
    bak_so = os.path.join(BAK_DIR, "qsa_dva_ops.orig.so")
    src_sha, so_sha, applied = current_state()
    if src_sha == ORIG_SRC_SHA and os.path.isfile(bak_so) and so_sha == sha_file(bak_so):
        print(f"[{TAG}] already baseline (src {src_sha[:16]} so {so_sha[:16]})")
        return 0
    if not os.path.isfile(bak_src) or not os.path.isfile(bak_so):
        if src_sha == ORIG_SRC_SHA:
            print(f"[{TAG}] baseline and no backups present; nothing to revert")
            return 0
        raise SystemExit(f"[{TAG}] REFUSE: backups missing under {BAK_DIR}")
    if sha_file(bak_src) != ORIG_SRC_SHA:
        raise SystemExit(f"[{TAG}] REFUSE: backup src sha mismatch")
    orig_so_sha = sha_file(bak_so)
    shutil.copy2(bak_src, SRC)
    so = find_so()
    shutil.copy2(bak_so, so)
    if sha_file(SRC) != ORIG_SRC_SHA or sha_file(so) != orig_so_sha:
        raise SystemExit(f"[{TAG}] revert verification failed")
    write_status(dict(
        applied=False,
        orig_src_sha=ORIG_SRC_SHA,
        orig_so_sha=orig_so_sha,
        plugin_sha=plugin_sha(),
        restored_src_sha=sha_file(SRC),
        restored_so_sha=sha_file(so),
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
    ))
    mirror_copy(STATUS_JSON, WS_BAK)
    print(f"[{TAG}] reverted: src={ORIG_SRC_SHA[:16]} so={orig_so_sha[:16]}")
    print(f"[{TAG}] NEXT (infra2/lead): rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache "
          "&& docker restart qwen4-35b-a3b-w8a8")
    return 0


def do_status():
    src_sha, so_sha, applied = current_state()
    st = read_status()
    bak_ok = os.path.isfile(os.path.join(BAK_DIR, "qsa_dva_kernels.cpp.orig")) and \
        os.path.isfile(os.path.join(BAK_DIR, "qsa_dva_ops.orig.so"))
    print(f"[{TAG}] applied={applied} src_sha={src_sha[:16]} so_sha={so_sha[:16]} "
          f"plugin_sha={plugin_sha()[:16]} backup={bak_ok} orig_src={ORIG_SRC_SHA[:16]} "
          f"orig_so={(st.get('orig_so_sha') or '?')[:16]} new_so={(st.get('new_so_sha') or '?')[:16]} "
          f"ts={st.get('ts', '?')}")
    return 0


def main():
    act = "status"
    for a in sys.argv[1:]:
        if a in ("--apply", "--revert", "--status"):
            act = a[2:]
        else:
            raise SystemExit(f"unknown arg {a}")
    if act == "apply":
        return do_apply()
    if act == "revert":
        return do_revert()
    return do_status()


if __name__ == "__main__":
    sys.exit(main())
