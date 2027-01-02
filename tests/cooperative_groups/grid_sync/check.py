# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for grid_group sync and its split barrier."""
import os
import resource
from pathlib import Path
import struct
import subprocess
import sys

BLOCKS, THREADS, ROUNDS, WORDS = 8, 64, 3, 12
N = BLOCKS * THREADS
M = 0xFFFFFFFF
ORDERS = ("ascending", "descending", "seeded:17")


def seed(rank, rnd):
    return ((rank * 0x9E3779B9) ^ (rnd * 0x85EBCA6B) ^ 0x5BD1E995) & M


def expected(fault):
    out = [0] * (N * WORDS)
    acc = [0] * N
    reads = [[0] * ROUNDS for _ in range(N)]
    for rnd in range(ROUNDS):
        a = [(seed(r, rnd) + acc[r]) & M for r in range(N)]
        if fault and rnd == 0:
            a[0] ^= 1
        acc = [a[(r + THREADS * (rnd + 1) + 5) % N] for r in range(N)]
        for r in range(N):
            reads[r][rnd] = acc[r]
    b = [(acc[r] * 3 + r) & M for r in range(N)]
    p6 = [b[(r * 7 + 3) % N] for r in range(N)]
    for r in range(N):
        # A generic thread_group copy of the grid reads type 0, size 0, rank 0;
        # get_type() of the grid itself is 0, its static id is 3.
        out[r * WORDS:(r + 1) * WORDS] = [1, N, r, *reads[r], p6[r], acc[r] ^ r, 0, 0, 0, 3 << 8]
    return struct.pack(f"<{len(out)}I", *out)


def main(executable):
    here = Path(__file__).parent
    normal_ref, control_ref = expected(False), expected(True)
    if (here / "gb10.bin").read_bytes() != normal_ref:
        raise ValueError("GB10 capture differs from the independent oracle")
    if (here / "gb10-control.bin").read_bytes() != control_ref:
        raise ValueError("GB10 control capture differs from the faulted oracle")
    changed = sum(x != y for x, y in zip(struct.iter_unpack("<I", normal_ref), struct.iter_unpack("<I", control_ref)))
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
    # A grid barrier in an ordinary launch traps on the device; the emulator must stop with a diagnostic.
    no_core = lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    run = subprocess.run([executable, "ordinary"], capture_output=True, timeout=60, preexec_fn=no_core)
    if run.returncode == 0 or b"cooperative launch" not in run.stderr:
        raise ValueError("grid sync in an ordinary launch did not stop with the expected diagnostic")
    print("ordinary launch: grid sync stops with a diagnostic")


if __name__ == "__main__":
    main(sys.argv[1])
