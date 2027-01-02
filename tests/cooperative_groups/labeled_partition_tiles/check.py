# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for labeled_partition of tiles of width 1..32 and of coalesced groups, with int, short, long long and pointer labels, and the collectives of each partition. Partitions are numbered by their lowest lane; meta_group_size counts the distinct labels in the parent."""
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, WORDS = 32, 4, 6, 64, 16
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

    xs0 = {t: operand(test, t) for t in lanes}
    xs = dict(xs0)
    if fault:
        xs[lanes[0]] ^= 1
    case = test % CASES
    label = {t: ((t * 7 + 4) % 5, -(t % 3), (t % 4) << 40, t % 3)[case] for t in lanes}
    order = []
    for t in lanes:
        if label[t] not in order:
            order.append(label[t])
    rows = []
    for t in lanes:
        sub = [u for u in lanes if label[u] == label[t]]
        n, r = len(sub), sub.index(t)
        v = [xs[u] for u in sub]
        row = split(xs0[t]) + [n, r, order.index(label[t]), len(order)]
        row.append(sum(1 << j for j in range(n) if v[j] & 1))
        row.append(int(any(w & 2 for w in v)))
        row.append(int(all(w >> 63 for w in v)))
        row += split(v[n - 1]) + split(v[r - 1] if r >= 1 else v[r]) + split(v[r + 1] if r + 1 < n else v[r])
        row.append(sum(1 << j for j in range(n) if v[j] & 3 == v[r] & 3))
        rows.append(row)
    return rows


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
