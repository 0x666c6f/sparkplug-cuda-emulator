# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for signed 32-bit default-operator scans."""
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, K = 32, 4, 6, 64, 1
WORDS = 2 + 3 * K
DENSE = WIDTHS * CASES
BLOCKS = DENSE + MASKS
M = (1 << 32) - 1
SPECIALS = (0x7FFFFFFF, -0x80000000, -1, 1, 0, 0x7FFFFFFE, -0x7FFFFFFF, 0x40000000, -0x40000000, 0x7FFFFFF0, -0x7FFFFFF0, 2, -2, 0x55555555, -0x55555556, 0x12345678)
ORDERS = ("ascending", "descending", "seeded:17")


def signed(v):
    return v - (1 << 32) if v >> 31 else v


def op(a, b):
    return (a + b) & M


def operand(test, t):
    case = test % CASES
    if case == 0:
        return SPECIALS[t % 16] & M
    if case == 1:
        return 0x7FFFFFFF if t & 1 else 0x80000000
    if case == 2:
        return M if t % 3 else t * 0x1111
    return (((test + 1) * 0x9E3779B9) ^ (t * 0x85EBCA6B)) & M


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
