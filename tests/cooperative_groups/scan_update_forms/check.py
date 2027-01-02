# SPDX-License-Identifier: Apache-2.0
"""Check the eight inclusive_scan_update and exclusive_scan_update overloads against an independent oracle and a GB10
capture.

    python3 -IB check.py EXECUTABLE GB10_BIN"""
import os, struct, subprocess, sys
from pathlib import Path

BLOCKS, LANES, GROUPS, LANE_WORDS, FINAL_WORDS = 4, 32, 7, 11, 10
MASKS = [0xFFFFFFFF, 0xFFFFFFFF, 0xA5F00F5A, 0x80000001]
ORDERS = ("ascending", "descending", "seeded:17")
M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
CALLS = ("inclusive atomic<int> plus", "inclusive atomic<int> sum", "exclusive atomic<unsigned> greater",
         "exclusive atomic<unsigned> sum", "inclusive atomic_ref<long long> minimum", "inclusive atomic_ref<long long> sum",
         "exclusive atomic_ref<unsigned> bit_xor", "exclusive atomic_ref<unsigned> sum")


def wrap(x, bits, signed):
    x &= (1 << bits) - 1
    return x - (1 << bits) if signed and x >> (bits - 1) else x


def seeds(g):
    return [-100 + g, 7 * g, 0x80000000 ^ g, (0xFFFFFFF0 + g) & M32, (1 << 40) ^ g, -5, 0x5A5A0000 | g, g]


# Each call: operator, width, signedness, inclusive; the destination takes the group's total with one atomic.
OPS = [(lambda a, b: a + b, 32, True, True), (lambda a, b: a + b, 32, True, True), (max, 32, False, False),
       (lambda a, b: a + b, 32, False, False), (min, 64, True, True), (lambda a, b: a + b, 64, True, True),
       (lambda a, b: a ^ b, 32, False, False), (lambda a, b: a + b, 32, False, False)]


def groups_of(block):
    if block == 0:
        return [(0, list(range(32)))]
    if block == 1:
        return [(1 + k, list(range(8 * k, 8 * k + 8))) for k in range(4)]
    return [(block + 3, [lane for lane in range(32) if MASKS[block] >> lane & 1])]


def oracle():
    rows = [[0xDEADBEEF] * LANE_WORDS for _ in range(BLOCKS * LANES)]
    finals = [None] * GROUPS
    for block in range(BLOCKS):
        for gid, members in groups_of(block):
            size, dest, results = len(members), seeds(gid), [[] for _ in members]
            for c, (op, bits, signed, inclusive) in enumerate(OPS):
                values = []
                for rank in range(size):
                    v = ((rank * 2654435761 ^ block * 0x9E37) & M32) % 1001 - 500
                    u = (rank * 0x45D9F3B ^ block << 20) & M32
                    w = (rank - 13) * 0x1234567891 ^ block
                    values.append([v, v, u, u, w, w, u, u][c])
                prefix, acc = [], None
                for x in values:
                    acc = x if acc is None else wrap(op(acc, x), bits, signed)
                    prefix.append(acc)
                old = dest[c]
                dest[c] = wrap(op(old, prefix[-1]), bits, signed)
                for rank in range(size):
                    mine = prefix[rank] if inclusive else (prefix[rank - 1] if rank else 0)
                    results[rank].append(wrap(op(old, mine), bits, signed))
            for rank, lane in enumerate(members):
                r = results[rank]
                rows[block * LANES + lane] = [rank | size << 8 | gid << 16, r[0] & M32, r[1] & M32, r[2], r[3],
                                              r[4] & M32, (r[4] & M64) >> 32, r[5] & M32, (r[5] & M64) >> 32, r[6], r[7]]
            d = dest
            finals[gid] = [d[0] & M32, d[1] & M32, d[2], d[3], d[4] & M32, (d[4] & M64) >> 32, d[5] & M32,
                           (d[5] & M64) >> 32, d[6], d[7]]
    words = [w for row in rows for w in row] + [w for f in finals for w in f]
    return struct.pack(f"<{len(words)}I", *words)


def where(i):
    w = i // 4
    if w < BLOCKS * LANES * LANE_WORDS:
        row, field = divmod(w, LANE_WORDS)
        what = "rank, size and group" if field == 0 else CALLS[[0, 1, 2, 3, 4, 4, 5, 5, 6, 7][field - 1]]
        return f"block {row // LANES} lane {row % LANES} {what}"
    g, field = divmod(w - BLOCKS * LANES * LANE_WORDS, FINAL_WORDS)
    return f"group {g} final destination of {CALLS[[0, 1, 2, 3, 4, 4, 5, 5, 6, 7][field]]}"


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
            print(f"{order}: GB10 bytes matched; the destinations read before the block sync rejected ({exc})")
        else:
            raise ValueError(f"{order}: a read before the block sync went unnoticed")


if __name__ == "__main__":
    main(*sys.argv[1:])
