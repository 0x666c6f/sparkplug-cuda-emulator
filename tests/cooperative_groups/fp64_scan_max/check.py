# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for binary64 maximum scans.

The oracle follows CUDA's scan order: at stride s every rank r >= s computes
op(own partial, partial of rank r - s). Exclusive results shift the inclusive
result up by one rank; rank 0 gets +0.0.
"""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, WORDS = 32, 4, 6, 64, 8
DENSE = WIDTHS * CASES
BLOCKS = DENSE + MASKS
M = (1 << 64) - 1
QUIET = 1 << 51
DEFAULT_NAN = 0xFFF8000000000000
SPECIALS = (0x0000000000000000, 0x8000000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x0000000000000001, 0x8000000000000001, 0x7fefffffffffffff, 0xffefffffffffffff, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000001234, 0xfff8000000005678, 0x7ff0000000000001, 0x000fffffffffffff, 0x3fb999999999999a, 0x0010000000000000)
ORDERS = ("ascending", "descending", "seeded:17")


def value(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def bits(v):
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def is_nan(b):
    return (b >> 52) & 0x7FF == 0x7FF and b & ((1 << 52) - 1) != 0


def add(a, b):
    # GB10 DADD: a NaN in the second operand wins, else the first operand's
    # NaN; either is returned quiet. Invalid sums give the default NaN.
    if is_nan(b):
        return b | QUIET
    if is_nan(a):
        return a | QUIET
    r = value(a) + value(b)
    return DEFAULT_NAN if math.isnan(r) else bits(r)


def op(a, b):
    return b if value(a) < value(b) else a


def operand(test, t):
    case = test % CASES
    if case == 0:
        return SPECIALS[t % 16]
    if case == 1:
        return 0x3FF0000000000000 + t * 0x0000000000100001
    if case == 2:
        return 0x3FB999999999999A if t % 3 else 0xBFD3333333333333
    return (((test + 1) * 0x9E3779B97F4A7C15) ^ (t * 0xBF58476D1CE4E5B9)) & M


def groups(block):
    if block < DENSE:
        size, test = 1 << (block // CASES), block % CASES
        return test, [list(range(i, i + size)) for i in range(0, LANES, size)]
    j = block - DENSE
    mask = 0xFFFFFFFF >> j if j < 32 else (0x9E3779B9 * (j + 1)) & 0xFFFFFFFF
    return j, [[t for t in range(LANES) if mask >> t & 1]]


def scan(values):
    out = list(values)
    stride = 1
    while stride < len(out):
        out = [op(v, out[r - stride]) if r >= stride else v for r, v in enumerate(out)]
        stride *= 2
    return out


def split(v):
    return [v & 0xFFFFFFFF, v >> 32]


def expected(fault):
    words = [(0xA5A50000 + i) & 0xFFFFFFFF for i in range(BLOCKS * LANES * WORDS)]
    for block in range(BLOCKS):
        test, members = groups(block)
        for group in members:
            values = [operand(test, t) for t in group]
            inc = scan([v ^ 1 if fault and r == 0 else v for r, v in enumerate(values)])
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
