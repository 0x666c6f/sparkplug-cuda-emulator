# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for binary_partition of tiles and coalesced groups, nested twice, a labeled_partition of the result and tiled_partition of a binary partition. A binary partition whose predicate is uniform keeps the parent's members with meta rank 0 of 1; otherwise false is meta rank 0 and true meta rank 1 of 2."""
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, WORDS = 32, 4, 6, 64, 18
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


def group_words(lanes, test, fault, coalesced, width):

    xs = {t: operand(test, t) for t in lanes}
    if fault:
        xs[lanes[0]] ^= 1

    def binary(parent, pred, meta):
        yes = [u for u in parent if pred(u)]
        if not yes or len(yes) == len(parent):
            return {u: (parent, 0, 1) for u in parent}
        no = [u for u in parent if not pred(u)]
        return {u: ((yes, 1, 2) if pred(u) else (no, 0, 2)) for u in parent}

    rows = {}
    A = binary(lanes, lambda u: (u * 5 + test) % 3 == 0, None)
    for t in lanes:
        a, am, an = A[t]
        B = binary(a, lambda u: u & 1 == 1, None)
        b, bm, bn = B[t]
        labels = []
        for u in b:
            if (u % 4) // 2 not in labels:
                labels.append((u % 4) // 2)
        c = [u for u in b if (u % 4) // 2 == (t % 4) // 2]
        ra = a.index(t)
        if len(a) <= 2:
            e, em, en = a, am, an
        else:
            e = a[ra // 2 * 2:ra // 2 * 2 + 2]
            em, en = ra // 2, (len(a) + 1) // 2
        row = [len(a), ra, am, an, len(b), b.index(t), bm, bn, len(c), c.index(t), labels.index((t % 4) // 2), len(labels),
               len(e), e.index(t), em, en, xs[b[0]] & M32, sum(1 << j for j, u in enumerate(e) if xs[u] & 1)]
        rows[t] = row
    return [rows[t] for t in lanes]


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
