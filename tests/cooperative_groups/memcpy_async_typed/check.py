# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for typed and aligned cooperative_groups::memcpy_async.

The oracle follows CUDA 13.5's dispatch. A static alignment hint of 4, 8 or
16 (from the element type, capped at 16, or from an aligned size) copies
only whole segments of that size; a smaller remainder is not copied. Hints
of 1 and 2 pick the alignment from the lowest set bit of (src ^ dst) & 15
(16 if none, never below the hint); a count below that alignment falls back
to the hint, and a 2-byte path copies count // 2 shorts. The element-count
overload copies the smaller of the two counts. Both buffers start 16-byte
aligned and every offset below is a byte offset.
"""
import os
from pathlib import Path
import subprocess
import sys

TABLE = (
    (0, 0, 0, 0, 0), (0, 4, 0, 6, 0), (0, 4, 8, 12, 0), (0, 12, 4, 17, 0), (0, 0, 4, 64, 0), (0, 8, 0, 100, 0),
    (1, 0, 0, 8, 0), (1, 8, 0, 12, 0), (1, 0, 8, 20, 0), (1, 16, 8, 64, 0), (1, 8, 16, 100, 0),
    (2, 0, 0, 16, 0), (2, 16, 0, 20, 0), (2, 0, 16, 48, 0), (2, 32, 16, 100, 0),
    (3, 4, 0, 10, 0), (3, 0, 4, 64, 0), (3, 8, 12, 99, 0),
    (4, 8, 0, 20, 0), (4, 0, 8, 64, 0), (4, 16, 8, 101, 0),
    (5, 16, 0, 20, 0), (5, 0, 16, 64, 0), (5, 32, 16, 100, 0),
    (6, 0, 0, 5, 9), (6, 2, 0, 7, 3), (6, 2, 6, 20, 20), (6, 4, 2, 33, 40), (6, 6, 10, 9, 1),
    (7, 0, 0, 5, 9), (7, 4, 8, 12, 7), (7, 8, 4, 0, 3),
    (8, 1, 2, 20, 30), (8, 5, 1, 40, 33), (8, 0, 0, 50, 60),
    (9, 0, 0, 5, 9), (9, 16, 32, 12, 13), (9, 32, 16, 3, 30),
)
WINDOW = 176
ORDERS = ("ascending", "descending", "seeded:17")


def dispatch(hint, d, s, count):
    if hint in (4, 8, 16):
        return count // hint * hint
    diff = (d ^ s) & 15
    a = 16
    for bit in (8, 4, 2, 1):
        if bit >= hint and bit & diff:
            a = bit
    if count < a:
        a = hint
    return count - count % 2 if a == 2 else count


def copied(kind, d, s, a, b):
    if kind <= 5:
        return dispatch((4, 8, 16, 4, 8, 16)[kind], d, s, a)
    size, hint = {6: (2, 2), 7: (4, 4), 8: (1, 1), 9: (4, 16)}[kind]
    return dispatch(hint, d, s, min(a, b) * size)


def expected(fault):
    src = bytearray((i * 53 + 7) & 0xFF for i in range(256))
    if fault:
        src[44] ^= 1
    out = bytearray()
    for c, (kind, d, s, a, b) in enumerate(TABLE):
        w = bytearray((0xC3 ^ i ^ c) & 0xFF for i in range(WINDOW))
        n = copied(kind, d, s, a, b)
        w[d:d + n] = src[s:s + n]
        out += w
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
