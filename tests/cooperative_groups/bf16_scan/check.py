# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for inclusive_scan and exclusive_scan of __nv_bfloat16 with plus, less and greater. CUDA's order is reproduced: tiles and a full coalesced group combine by an xor butterfly, so each lane applies op(own, partner) and lanes may keep different signed zeros or NaNs; a partial coalesced group takes the inclusive scan of its last lane. The oracle adds in double precision and rounds to nearest even; a NaN result is 0x7fff."""
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, WORDS = 32, 4, 6, 64, 8
DENSE = WIDTHS * CASES
BLOCKS = DENSE + MASKS
M32, M64 = 0xFFFFFFFF, (1 << 64) - 1
SPECIALS = (0, 0x8000000000000000, 0x7FF8000000001234, 0xFFF0000000000001, 0x00000000FFFFFFFF,
            0xFFFFFFFF00000000, 0x3FF0000000000000, 0x0123456789ABCDEF)
ORDERS = ("ascending", "descending", "seeded:17")


def operand(test, t):
    if test % CASES == 0:
        return SPECIALS[t % 8]
    return (((test + 1) * 0x9E3779B97F4A7C15) ^ (t * 0xBF58476D1CE4E5B9)) & M64


def split(v):
    return [v & M32, (v >> 32) & M32]

import math

HALF = (10, 15)
BF16 = (7, 127)
HALF_SPECIALS = (0x0000, 0x8000, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00,
                 0x7E01, 0xFE02, 0x0001, 0x8001, 0x3555, 0x0400, 0x3C01, 0x1400)
BF16_SPECIALS = (0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80,
                 0x7FC1, 0xFFC2, 0x0001, 0x8001, 0x3EAB, 0x0080, 0x3F81, 0x3400)


def is_nan(b, fmt):
    man, bias = fmt
    return (b >> man) & ((2 * bias + 1)) == 2 * bias + 1 and b & ((1 << man) - 1)


def value(b, fmt):
    man, bias = fmt
    sign = -1.0 if b & 0x8000 else 1.0
    e, m = (b >> man) & (2 * bias + 1), b & ((1 << man) - 1)
    if e == 2 * bias + 1:
        return sign * math.inf if not m else math.nan
    if e == 0:
        return sign * m * 2.0 ** (1 - bias - man)
    return sign * (1 + m / 2 ** man) * 2.0 ** (e - bias)


def bits(x, fmt):
    # Round to nearest even from a double; exact for one addition of two values.
    man, bias = fmt
    sign = 0x8000 if math.copysign(1.0, x) < 0 else 0
    a = abs(x)
    if a == math.inf:
        return sign | ((2 * bias + 1) << man)
    if a == 0:
        return sign
    e = math.frexp(a)[1] - 1
    e = max(e, 1 - bias)
    q = a / 2.0 ** (e - man)
    n = math.floor(q)
    rest = q - n
    if rest > 0.5 or (rest == 0.5 and n & 1):
        n += 1
    if n >= 2 << man:
        n >>= 1
        e += 1
    if n < 1 << man:
        return sign | n
    if e + bias >= 2 * bias + 1:
        return sign | ((2 * bias + 1) << man)
    return sign | ((e + bias) << man) | (n - (1 << man))


def make_ops(fmt):
    canonical = 0x7FFF

    def add(a, b):
        if is_nan(a, fmt) or is_nan(b, fmt):
            return canonical
        r = value(a, fmt) + value(b, fmt)
        return canonical if math.isnan(r) else bits(r, fmt)

    def less(a, b):
        return b if value(b, fmt) < value(a, fmt) else a

    def greater(a, b):
        return b if value(a, fmt) < value(b, fmt) else a
    return add, less, greater


def reduce_all(vals, op, coalesced):
    n = len(vals)
    if not coalesced or n == 32:
        out = list(vals)
        m = n // 2
        while m:
            out = [op(out[r], out[r ^ m]) for r in range(n)]
            m //= 2
        return out
    return [scan(vals, op)[-1]] * n


def scan(vals, op):
    out = list(vals)
    s = 1
    while s < len(out):
        out = [op(v, out[r - s]) if r >= s else v for r, v in enumerate(out)]
        s *= 2
    return out


def inputs(lanes, test, fault, specials):
    vals0 = [specials[t % 16] if test % CASES == 0 else operand(test, t) & 0xFFFF for t in lanes]
    vals = [v ^ 1 if fault and r == 0 else v for r, v in enumerate(vals0)]
    return vals0, vals


def group_words(lanes, test, fault, coalesced, width):

    add, less, greater = make_ops(BF16)
    vals0, vals = inputs(lanes, test, fault, BF16_SPECIALS)
    inc = [scan(vals, op) for op in (add, less, greater)]
    exc = [[0] + c[:-1] for c in inc]
    return [[vals0[r], r] + [c[r] for c in inc] + [c[r] for c in exc] for r in range(len(lanes))]


def layout(block):
    if block < DENSE:
        width, test = 1 << (block // CASES), block % CASES
        return test, [list(range(i, i + width)) for i in range(0, LANES, width)], False, width
    j = block - DENSE
    mask = M32 >> j if j < 32 else (0x9E3779B9 * (j + 1)) & M32
    return j, [[t for t in range(LANES) if mask >> t & 1]], True, 0


def expected(fault):
    words = [(0xA5A50000 + i) & M32 for i in range(BLOCKS * LANES * WORDS)]
    for block in range(BLOCKS):
        test, groups, coalesced, width = layout(block)
        for lanes in groups:
            rows = group_words(lanes, test, fault, coalesced, width)
            for t, row in zip(lanes, rows):
                assert len(row) == WORDS
                base = (block * LANES + t) * WORDS
                words[base:base + WORDS] = [w & M32 for w in row]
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
        normal = subprocess.check_output([executable], env=env, timeout=60)
        control = subprocess.check_output([executable, "fault"], env=env, timeout=60)
        if normal != normal_ref:
            raise ValueError(f"{order}: result differs from GB10")
        if control != control_ref:
            raise ValueError(f"{order}: faulted control differs from GB10")
        print(f"{order}: {len(normal)}-byte result and control match GB10; the one-bit fault changes {changed} words")


if __name__ == "__main__":
    main(sys.argv[1])
