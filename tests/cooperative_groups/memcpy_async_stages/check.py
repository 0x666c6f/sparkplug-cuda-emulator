# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for cooperative_groups::wait_prior over memcpy_async stages.

Four memcpy_async batches go out back to back; region k of a group is read
only after wait_prior<3 - k> (wait for k = 3), when CUDA guarantees that
batch k has landed. Batch k copies region - 16 k bytes from source offset
k * region + 16 k with a 16-byte aligned count, so the rest of the region
keeps its fill. Mode 0 runs the pipeline on the whole block (and records
the untouched second half), mode 1 on each 32-thread tile.
"""
import os
from pathlib import Path
import subprocess
import sys

STAGES, REGION, GROUPS, ROUNDS = 4, 256, 2, 3
PER_ROUND = GROUPS * STAGES * REGION
ORDERS = ("ascending", "descending", "seeded:17")


def expected(fault):
    src = bytearray((i * 101 + 17) & 0xFF for i in range(ROUNDS * PER_ROUND + 64))
    if fault:
        src[PER_ROUND + 2 * REGION + 40] ^= 1
    out = bytearray()
    for mode in range(2):
        for rnd in range(ROUNDS):
            sh = bytearray((0x3C ^ i ^ rnd ^ (mode << 7)) & 0xFF for i in range(PER_ROUND))
            for g in range(1 if mode == 0 else 2):
                base = g * STAGES * REGION
                frm = rnd * PER_ROUND + g * STAGES * REGION
                for k in range(STAGES):
                    n = REGION - 16 * k
                    sh[base + k * REGION:base + k * REGION + n] = src[frm + k * REGION + 16 * k:frm + k * REGION + 16 * k + n]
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
