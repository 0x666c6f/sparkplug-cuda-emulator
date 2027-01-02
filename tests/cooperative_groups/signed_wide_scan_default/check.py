# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for signed 64-bit default-operator scans."""
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, K = 32, 4, 6, 64, 2
WORDS = 2 + 3 * K
DENSE = WIDTHS * CASES
BLOCKS = DENSE + MASKS
M = (1 << 64) - 1
SPECIALS = (0x7FFFFFFFFFFFFFFF, -0x8000000000000000, -1, 1, 0, 0xFFFFFFFF, 0x100000000, -0x100000000, -0xFFFFFFFF, 0x7FFFFFFF80000000, -0x7FFFFFFFFFFFFFFF, 0x5555555555555555, -0x5555555555555556, 0x80000000, -0x80000000, 0x123456789ABCDEF)
ORDERS = ("ascending", "descending", "seeded:17")


def signed(v):
    return v - (1 << 64) if v >> 63 else v


def op(a, b):
    return (a + b) & M


def operand(test, t):
    case = test % CASES
    if case == 0:
        return SPECIALS[t % 16] & M
    if case == 1:
        return 0x7FFFFFFFFFFFFFFF if t & 1 else 0x8000000000000000
    if case == 2:
        return M if t % 3 else t * 0x1111
    return (((test + 1) * 0x9E3779B97F4A7C15) ^ (t * 0xBF58476D1CE4E5B9)) & M


def groups(block):
    if block < DENSE:
        size, test = 1 << (block // CASES), block % CASES
        return test, [list(range(i, i + size)) for i in range(0, LANES, size)]
    j = block - DENSE
    mask = 0xFFFFFFFF >> j if j < 32 else (0x9E3779B9 * (j + 1)) & 0xFFFFFFFF
    return j, [[t for t in range(LANES) if mask >> t & 1]]


def split(v):
    return [(v >> (32 * i)) & 0xFFFFFFFF for i in range(K)]


def expected(fault):
    words = [(0xA5A50000 + i) & 0xFFFFFFFF for i in range(BLOCKS * LANES * WORDS)]
    for block in range(BLOCKS):
        test, members = groups(block)
        for group in members:
            values = [operand(test, t) for t in group]
            used = [v ^ 1 if fault and r == 0 else v for r, v in enumerate(values)]
            inc = []
            for v in used:
                inc.append(v if not inc else op(inc[-1], v))
            for rank, t in enumerate(group):
                base = (block * LANES + t) * WORDS
                exc = inc[rank - 1] if rank else 0
                words[base:base + WORDS] = split(values[rank]) + [rank, len(group)] + split(inc[rank]) + split(exc)
    return struct.pack(f"<{len(words)}I", *words)


def main(executable):
    here = Path(__file__).parent
    normal_ref, control_ref = expected(False), expected(True)
    if (here / "gb10.bin").read_bytes() != normal_ref:
        raise ValueError("GB10 capture differs from the independent oracle")
    if (here / "gb10-control.bin").read_bytes() != control_ref:
        raise ValueError("GB10 control capture differs from the faulted oracle")
    changed = sum(a != b for a, b in zip(struct.iter_unpack("<I", normal_ref), struct.iter_unpack("<I", control_ref)))
    if not changed:
        raise ValueError("the one-bit fault is not observable")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "fault"], env=env, timeout=30)
        if normal != normal_ref:
            raise ValueError(f"{order}: result differs from GB10")
        if control != control_ref:
            raise ValueError(f"{order}: faulted control differs from GB10")
        print(f"{order}: {len(normal)}-byte result and control match GB10; "
              f"the one-bit fault changes {changed} words")


if __name__ == "__main__":
    main(sys.argv[1])
