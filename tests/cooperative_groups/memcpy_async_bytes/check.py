# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for byte-count cooperative_groups::memcpy_async.

The oracle follows CUDA 13.5's dispatch for a byte count without an
alignment hint: the alignment is the lowest set bit of (src ^ dst) & 15, or
16 if none; a count smaller than that alignment copies bytewise. A 2-byte
alignment copies count // 2 shorts, so an odd last byte is not copied.
Every other path copies all bytes. Both buffers start 16-byte aligned.
A 2-byte-unit copy between two odd addresses traps on GB10; those cases
are skipped in the capture and must stop in the emulator.
"""
import os
import resource
from pathlib import Path
import subprocess
import sys

DST = (0, 1, 2, 3, 4, 8)
SRC = (0, 1, 2, 4, 5, 8, 12)
SIZES = (0, 1, 3, 15, 16, 17, 64, 100)
WINDOW = 144
CASES = len(DST) * len(SRC) * len(SIZES)
ORDERS = ("ascending", "descending", "seeded:17")


def copied(d, s, z):
    diff = (d ^ s) & 15
    a = 16
    for bit in (8, 4, 2, 1):
        if bit & diff:
            a = bit
    if z < a:
        a = 1
    return z - (z & 1) if a == 2 else z


def traps(d, s, z):
    # 2-byte units between two odd addresses: a misaligned-address trap on GB10.
    return z >= 2 and ((d ^ s) & 3) == 2 and d & 1


def expected(fault):
    src = bytearray((i * 37 + 11) & 0xFF for i in range(512))
    if fault:
        src[40] ^= 1
    out = bytearray()
    for kind in ("shared", "global"):
        for c in range(CASES):
            d, s, z = DST[c // (len(SRC) * len(SIZES))], SRC[c // len(SIZES) % len(SRC)], SIZES[c % len(SIZES)]
            base = 0xC3 if kind == "shared" else 0x5A
            w = bytearray((base ^ i ^ c) & 0xFF for i in range(WINDOW))
            if not traps(d, s, z):
                n = copied(d, s, z)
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
    no_core = lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    run = subprocess.run([executable, "trap"], capture_output=True, timeout=60, preexec_fn=no_core)
    if run.returncode == 0 or b"misaligned address" not in run.stderr:
        raise ValueError("a 2-byte copy between odd addresses did not stop with the expected diagnostic")
    print("odd 2-byte-unit copy: stops with a misaligned-address diagnostic, where GB10 traps")


if __name__ == "__main__":
    main(sys.argv[1])
