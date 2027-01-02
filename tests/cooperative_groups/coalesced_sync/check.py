# SPDX-License-Identifier: Apache-2.0
"""Check coalesced_group::sync over 64 lane masks against an independent oracle and a GB10 capture.

    python3 -IB check.py EXECUTABLE GB10_BIN"""
import os, struct, subprocess, sys
from pathlib import Path

MASKS, LANES, WORDS = 64, 32, 4
ORDERS = ("ascending", "descending", "seeded:17")
FIELDS = ("rank and size", "read after sync", "read after second sync", "num_threads")
M32 = 0xFFFFFFFF


def mask_of(block):
    m = (block * 0x9E3779B1 & M32) ^ (block << 17 & M32) ^ ((block * 0x85EBCA6B & M32) >> 7)
    return M32 if block == 0 else m | 1


def oracle():
    words = []
    for block in range(MASKS):
        mask = mask_of(block)
        members = [lane for lane in range(LANES) if mask >> lane & 1]
        size = len(members)
        for lane in range(LANES):
            if lane not in members:
                words += [0xDEADBEEF] * WORDS
                continue
            rank = members.index(lane)
            mirror, nxt = members[size - 1 - rank], members[(rank + 1) % size]
            words += [rank | size << 8,
                      0x10000000 | block << 16 | mirror << 8 | (size - 1 - rank),
                      0x20000000 | block << 16 | nxt << 8 | ((rank + 1) % size ^ 0x15),
                      size]
    return struct.pack(f"<{len(words)}I", *words)


def compare(raw, want, what):
    if len(raw) != len(want):
        raise ValueError(f"{what}: {len(raw)} bytes, expected {len(want)}")
    for i in range(0, len(raw), 4):
        if raw[i:i + 4] != want[i:i + 4]:
            row, field = divmod(i // 4, WORDS)
            block, lane = divmod(row, LANES)
            got, exp = struct.unpack_from("<I", raw, i)[0], struct.unpack_from("<I", want, i)[0]
            raise ValueError(f"{what}: mask {block} ({mask_of(block):#010x}) lane {lane} {FIELDS[field]}: {got:#x} != {exp:#x}")


def main(exe, capture):
    gb10 = Path(capture).read_bytes()
    compare(gb10, oracle(), "GB10")
    print(f"GB10: {len(gb10):,} bytes over {MASKS} masks equal the oracle")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([exe], env=env, timeout=60), gb10, order)
        stale = subprocess.check_output([exe, "skip-sync"], env=env, timeout=60)
        try:
            compare(stale, gb10, f"{order} skip-sync")
        except ValueError as exc:
            print(f"{order}: GB10 bytes matched; the reads without sync rejected ({exc})")
        else:
            raise ValueError(f"{order}: a missing coalesced sync went unnoticed")


if __name__ == "__main__":
    main(*sys.argv[1:])
