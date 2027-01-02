# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for cooperative_groups::memcpy_async issued by tiles and coalesced groups.

Each group copies into its own 128-byte shared slot, from source offset
slot * 128 + 16. Odd count indices use an aligned<16> byte count (whole
16-byte segments; on tiles, lanes past the remainder repeat the last
segment, which writes the same bytes); even indices copy a plain byte count
from offset +4 to offset +2. There (src ^ dst) & 15 = 6, so CUDA copies
count // 2 shorts at even addresses and drops an odd last byte.
"""
import os
from pathlib import Path
import subprocess
import sys

COUNTS = (0, 16, 48, 80, 112, 37, 100)
THREADS, SLOT, SLOTS, MODES = 64, 128, 64, 6
PER_CASE = SLOTS * SLOT
ORDERS = ("ascending", "descending", "seeded:17")
SPARSE = [t for t in range(32) if (0x9E3779B9 >> t) & 1]


def groups(mode):
    if mode < 4:
        width = (1, 2, 8, 32)[mode]
        return list(range(THREADS // width))
    if mode == 4:
        return [0, 1] if SPARSE else []
    return [0]


def copied(c):
    z = COUNTS[c]
    if c % 2:
        return 0, 0, z // 16 * 16
    # dst +2, src +4: (src ^ dst) & 15 = 6, so 2-byte units at even addresses
    return 2, 4, z if z < 2 else z - z % 2


def expected(fault):
    src = bytearray((i * 29 + 3) & 0xFF for i in range(SLOTS * SLOT + 64))
    if fault:
        src[16 + 2 * SLOT + 20] ^= 1
    out = bytearray()
    for m in range(MODES):
        for c in range(len(COUNTS)):
            sh = bytearray((0xC3 ^ i ^ (c << 4) ^ m) & 0xFF for i in range(PER_CASE))
            d, s, n = copied(c)
            for g in groups(m):
                base, frm = g * SLOT, g * SLOT + 16
                sh[base + d:base + d + n] = src[frm + s:frm + s + n]
            out += sh
    return bytes(out)


def main(executable):
    here = Path(__file__).parent
    normal_ref, control_ref = expected(False), expected(True)
    if (here / "gb10.bin").read_bytes() != normal_ref:
        raise ValueError("GB10 capture differs from the independent oracle")
    if (here / "gb10-control.bin").read_bytes() != control_ref:
        raise ValueError("GB10 control capture differs from the faulted oracle")
    changed = sum(a != b for a, b in zip(normal_ref, control_ref))
    if not changed:
        raise ValueError("the one-bit fault is not observable")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=60)
        control = subprocess.check_output([executable, "fault"], env=env, timeout=60)
        if normal != normal_ref:
            raise ValueError(f"{order}: result differs from GB10")
        if control != control_ref:
            raise ValueError(f"{order}: faulted control differs from GB10")
        print(f"{order}: {len(normal)}-byte result and control match GB10; the flipped source bit changes {changed} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
