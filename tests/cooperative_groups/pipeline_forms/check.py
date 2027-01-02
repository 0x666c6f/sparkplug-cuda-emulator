# SPDX-License-Identifier: Apache-2.0
"""Check the pipeline forms of memcpy_async, wait and wait_prior, this_thread_block(block_tile_memory&) and the tile
conversion operator against an independent oracle and a GB10 capture.

    python3 -IB check.py EXECUTABLE GB10_BIN"""
import os, struct, subprocess, sys
from pathlib import Path

BLOCKS, THREADS, TILES = 2, 64, 2
A_SRC, B_SRC, C_SRC = 41, 50, 23
A_N, B_N, C_N = 37, 50, 23  # the shorter of the two counts of each copy
META, PER_THREAD = 4, 6
COPIED = A_N + B_N + (C_N + 1) // 2
BLOCK_WORDS = META + THREADS * PER_THREAD + TILES * COPIED
ORDERS = ("ascending", "descending", "seeded:17")
M32 = 0xFFFFFFFF


def oracle():
    source = [(i * 2654435761 ^ 0x5BD1E995) & M32 for i in range(BLOCKS * TILES * (A_SRC + B_SRC + C_SRC))]
    shorts_at = BLOCKS * TILES * (A_SRC + B_SRC)
    shorts = []
    for w in source[shorts_at:]:
        shorts += [w & 0xFFFF, w >> 16]
    words = []
    for b in range(BLOCKS):
        words += [8, 8, 8, THREADS]  # block_tile_memory holds no bytes on sm_121: the scratch is reserved shared memory
        for t in range(THREADS):
            k, lane, h = t // 32, t % 32, t % 16
            src = (t * 5 + 3) % 32
            words += [lane | k << 8 | TILES << 16,
                      h | (lane // 16) << 8 | 2 << 16,  # a 16-tile of a 32-tile counts within that tile
                      ((k * 32 + src) * 7 + b) & M32,
                      ((t - h + 15 - h) * 11 + b) & M32,
                      sum(1 << i for i in range(32) if ((k * 32 + i) * 3 + b) % 5 == 0),
                      1]  # lane 9 of each 16-tile raises the predicate of any
        for k in range(TILES):
            ints = source[(b * TILES + k) * (A_SRC + B_SRC):]
            c = shorts[(b * TILES + k) * C_SRC:][:C_N]
            words += ints[:A_N] + ints[A_SRC:A_SRC + B_N]
            words += [c[2 * i] | (c[2 * i + 1] << 16 if 2 * i + 1 < C_N else 0) for i in range((C_N + 1) // 2)]
    return struct.pack(f"<{len(words)}I", *words)


def where(i):
    b, w = divmod(i // 4, BLOCK_WORDS)
    if w < META:
        return f"block {b} block_tile_memory word {w}"
    w -= META
    if w < THREADS * PER_THREAD:
        return f"block {b} thread {w // PER_THREAD} word {w % PER_THREAD}"
    k, w = divmod(w - THREADS * PER_THREAD, COPIED)
    part = "first copy" if w < A_N else "second copy" if w < A_N + B_N else "third copy"
    return f"block {b} tile {k} {part} word {w}"


def compare(raw, want, what):
    if len(raw) != len(want):
        raise ValueError(f"{what}: {len(raw)} bytes, expected {len(want)}")
    for i in range(0, len(raw), 4):
        if raw[i:i + 4] != want[i:i + 4]:
            got, exp = struct.unpack_from("<I", raw, i)[0], struct.unpack_from("<I", want, i)[0]
            raise ValueError(f"{what}: {where(i)}: {got:#x} != {exp:#x}")


def main(exe, capture):
    gb10 = Path(capture).read_bytes()
    compare(gb10, oracle(), "GB10")
    print(f"GB10: {len(gb10):,} bytes equal the oracle")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([exe], env=env, timeout=60), gb10, order)
        early = subprocess.check_output([exe, "early-read"], env=env, timeout=60)
        try:
            compare(early, gb10, f"{order} early-read")
        except ValueError as exc:
            print(f"{order}: GB10 bytes matched; the second copy read before its wait rejected ({exc})")
        else:
            raise ValueError(f"{order}: a read before the wait went unnoticed")


if __name__ == "__main__":
    main(*sys.argv[1:])
