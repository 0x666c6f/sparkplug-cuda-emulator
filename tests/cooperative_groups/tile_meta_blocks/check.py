# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for tile metadata in blocks of 1, 3 and 5 warps.

For tiled_partition<N> of a block of B threads, thread t has rank t % N,
size N, meta_group_rank t // N and meta_group_size B / N. Half tiles of a
tile have meta rank (t % N) // (N / 2) of 2. Dynamic tiles through
thread_group have the same rank and size. The control launches the 3-warp
case with 4 warps.
"""
import os
from pathlib import Path
import struct
import subprocess
import sys

WORDS, LAUNCHES, MAX_THREADS = 48, 3, 160
SHAPES = (32, 96, 160)
ORDERS = ("ascending", "descending", "seeded:17")


def expected(fault):
    out = []
    for l in range(LAUNCHES):
        threads = 128 if fault and l == 1 else SHAPES[l]
        words = [(0xA5A50000 + i + (l << 24)) & 0xFFFFFFFF for i in range(MAX_THREADS * WORDS)]
        for t in range(threads):
            row = []
            for k in range(6):
                n = 1 << k
                r = t % n
                half = 0xFFFFFFFF if n == 1 else (r // (n // 2)) | (2 << 8) | ((r % (n // 2)) << 16)
                row += [r, n, t // n, threads // n, half, r | (n << 16), r | (n << 16), n]
            words[t * WORDS:(t + 1) * WORDS] = row
        out += words
    return struct.pack(f"<{len(out)}I", *out)


def main(executable):
    here = Path(__file__).parent
    normal_ref, control_ref = expected(False), expected(True)
    if (here / "gb10.bin").read_bytes() != normal_ref:
        raise ValueError("GB10 capture differs from the independent oracle")
    if (here / "gb10-control.bin").read_bytes() != control_ref:
        raise ValueError("GB10 control capture differs from the faulted oracle")
    changed = sum(a != b for a, b in zip(struct.iter_unpack("<I", normal_ref), struct.iter_unpack("<I", control_ref)))
    if not changed:
        raise ValueError("the control is not observable")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=60)
        control = subprocess.check_output([executable, "fault"], env=env, timeout=60)
        if normal != normal_ref:
            raise ValueError(f"{order}: result differs from GB10")
        if control != control_ref:
            raise ValueError(f"{order}: control differs from GB10")
        print(f"{order}: {len(normal)}-byte result and control match GB10; the 4-warp control changes {changed} words")


if __name__ == "__main__":
    main(sys.argv[1])
