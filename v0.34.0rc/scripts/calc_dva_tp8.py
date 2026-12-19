#!/usr/bin/env python3
"""Reproduce DVA tiered-KV capacity math for the 8x910B4 TP8 Qwen4 W8A8 stack.

Geometry from v0.34 109 logs / v41a2 calc:
  11 QSA_MAIN layers (10 target + 1 MTP), block=768, per-rank num_kv_heads=1,
  head_dim=256 bf16; GDN 30 layers -> 10 slots/group x 3 groups; PLE 1 layer.
DVA formulas transcribed from repo qsa_dva_plugin.py:379-622 / 124-138.
DVA runs both tiers on the *same* 2x32GB/2x64GB sources; TP8 uses same per-rank geometry.
"""
from __future__ import annotations
import math

GiB = 1 << 30
AVAIL = 19_076_301_920  # v41a2: 109 log "available 19076301920 bytes" for 2017 blocks
BLOCK = 768
QSA_LAYERS = 11
HEAD = 256
KV_HEADS = 1
GDN_SLOTS = 10
GDN_LAYERS = 30
GDN_BLOCKS = 512
PLE_BLOCKS = 512
PLE_BLOCK_BYTES = 229_376       # v41a2 calc: PLE private bank/block (num_spec=5)
R4 = 3_360                       # raw circular indexer ring / block
R5 = 49_152                      # compressed indexer / block
ALIGN = 16
SCRATCH_RESERVE = 640 * 1024 * 1024
# GDN compact page (r1+r2+r3): conv 1024*(3+5)*2=16384, ssm 4*128*128*4=262144,
# replay r3 4*(5+1)*257*4=24672 (only with --use-replayssm; 0 otherwise)
GDN_PAGE_NO_REPLAY = 278_528
GDN_PAGE_REPLAY = 303_200
MODES = {
    0: ("BF16",      512, 512, 512, 512),
    1: ("INT8_G32",  288, 288, 288, 288),
    2: ("K8V4_TQ",   288, 160, 288, 160),
    3: ("K4V4_TQ",   160, 160, 160, 160),
    4: ("HYB_INT8",  512, 512, 288, 288),
    5: ("HYB_K8V4",  512, 512, 288, 160),
    6: ("HYB_K4V4",  512, 512, 160, 160),
}

def round_up(x, a):
    return (x + a - 1) // a * a

def l1_per_block(mode):
    _, lk, lv, _, _ = MODES[mode]
    return QSA_LAYERS * BLOCK * (lk + lv)

def l2_per_block(mode):
    _, _, _, lk, lv = MODES[mode]
    return QSA_LAYERS * BLOCK * (lk + lv)

HBM_PER_BLOCK = QSA_LAYERS * (R4 + R5)  # d4+d5 in HBM, linear in num_blocks

def fixed_hbm(l1_blocks, mode, gdn_page=GDN_PAGE_REPLAY, gdn_blocks=GDN_BLOCKS, ple_blocks=PLE_BLOCKS, scratch=SCRATCH_RESERVE):
    gdn_slot_stride = round_up(gdn_blocks * gdn_page, ALIGN)
    return (GDN_SLOTS * gdn_slot_stride
            + ple_blocks * PLE_BLOCK_BYTES
            + l1_blocks * l1_per_block(mode)
            + scratch)

def tiered_capacity(mode, l1_blocks, dva_gb, gdn_page=GDN_PAGE_REPLAY):
    """Reproduce patched_kv_config: num_blocks = min(hbm_max, l1 + dva_max)."""
    fixed = fixed_hbm(l1_blocks, mode, gdn_page)
    avail_for_qsa = max(HBM_PER_BLOCK, AVAIL - fixed)
    hbm_max = max(1, avail_for_qsa // HBM_PER_BLOCK)
    dva_budget = max(0, int(dva_gb * GiB) - 128 * 1024 * 1024)
    dva_max = max(0, dva_budget // l2_per_block(mode))
    target = max(1, l1_blocks + dva_max)
    blocks = min(hbm_max, target)
    eff_l1 = min(l1_blocks, blocks)
    eff_dva = blocks - eff_l1
    host_bytes = eff_dva * l2_per_block(mode)
    hbm_used = fixed + blocks * HBM_PER_BLOCK
    return dict(blocks=blocks, l1=eff_l1, l2=eff_dva, tokens=blocks * BLOCK,
                host_gib=host_bytes / GiB, reserve_gib=math.ceil((host_bytes + 64 * 1024 * 1024) / GiB),
                hbm_gib=hbm_used / GiB, hbm_avail_gib=AVAIL / GiB, capped=(blocks == hbm_max))

def pure_hbm_capacity(mode, gdn_page=GDN_PAGE_REPLAY):
    """DVA offload enabled but DVA_GB=0, HBM_BLOCKS very large -> all L1 HBM."""
    overhead = GDN_SLOTS * round_up(GDN_BLOCKS * gdn_page, ALIGN) + PLE_BLOCKS * PLE_BLOCK_BYTES + SCRATCH_RESERVE
    per = l1_per_block(mode) + HBM_PER_BLOCK
    blocks = int((AVAIL - overhead) // per)
    return dict(blocks=blocks, tokens=blocks * BLOCK, l1=blocks, l2=0,
                hbm_gib=(overhead + blocks * per) / GiB, overhead_gib=overhead / GiB,
                per_block_mb=per / (1024 * 1024), l1_mb=l1_per_block(mode) / (1024 * 1024))

if __name__ == "__main__":
    print("current baseline: pool block 9,457,760 B, 2017 blocks = 1,549,056 tok, 17.76 GiB HBM; log 1,515,361 tok / 1.45x@1M")
    print("\n== pure-HBM compressed L1 (DVA_GB=0, all blocks L1; RecoverSSM r3 included; GDN=512/PLE=512/scratch=640MiB) ==")
    for m in (0, 1, 2, 3):
        r = pure_hbm_capacity(m)
        print(f" mode {m} {MODES[m][0]:9s}: blocks={r['blocks']:5d} tokens={r['tokens']/1e6:5.2f}M ({r['tokens']/1048576:4.2f}x 1M) "
              f"HBM={r['hbm_gib']:5.2f}/{AVAIL/GiB:.2f}GiB per_block={r['per_block_mb']:.2f}MB l1={r['l1_mb']:.2f}MB")
    print("\n== tiered L1 HBM + L2 host (HYB_K4V4 mode 6, RecoverSSM r3) ==")
    for l1, gb in [(352, 36), (352, 17), (352, 8), (200, 17), (0, 17), (0, 36)]:
        r = tiered_capacity(6, l1, gb)
        print(f" L1={l1:4d} DVA_GB={gb:2d}: blocks={r['blocks']:6d} L1={r['l1']:4d} L2={r['l2']:6d} tokens={r['tokens']/1e6:5.2f}M "
              f"host={r['host_gib']:5.2f}GiB reserve={r['reserve_gib']:4d}GiB HBM={r['hbm_gib']:5.2f}GiB capped={r['capped']}")
    print("\n== tiered HYB_INT8 mode 4 (L1 bf16, L2 int8) ==")
    for l1, gb in [(352, 17), (194, 17), (0, 17)]:
        r = tiered_capacity(4, l1, gb)
        print(f" L1={l1:4d} DVA_GB={gb:2d}: blocks={r['blocks']:6d} tokens={r['tokens']/1e6:5.2f}M host={r['host_gib']:5.2f}GiB HBM={r['hbm_gib']:5.2f}GiB capped={r['capped']}")
    print("\n== balanced BF16 mode 0 ==")
    for l1, gb in [(200, 36), (352, 36), (0, 36)]:
        r = tiered_capacity(0, l1, gb)
        print(f" L1={l1:4d} DVA_GB={gb:2d}: blocks={r['blocks']:6d} tokens={r['tokens']/1e6:5.2f}M host={r['host_gib']:5.2f}GiB HBM={r['hbm_gib']:5.2f}GiB capped={r['capped']}")
