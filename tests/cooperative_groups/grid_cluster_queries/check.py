# SPDX-License-Identifier: Apache-2.0
"""Check grid_group's dim_clusters, num_clusters, cluster_index and cluster_rank against an independent oracle and a
GB10 capture.

    python3 -IB check.py EXECUTABLE GB10_BIN"""
import os, struct, subprocess, sys
from pathlib import Path

THREADS, WORDS = 32, 16
# grid, cluster (None: a launch without clusters, where each block is a cluster of its own)
SHAPES = [((4, 3, 2), (2, 1, 1)), ((2, 4, 2), (1, 2, 2)), ((6, 2, 1), (3, 2, 1)),
          ((8, 1, 1), (8, 1, 1)), ((3, 3, 3), (1, 1, 3)), ((3, 2, 2), None)]
ORDERS = ("ascending", "descending", "seeded:17")
FIELDS = ("dim_clusters.x", "dim_clusters.y", "dim_clusters.z", "num_clusters low", "num_clusters high",
          "cluster_index.x", "cluster_index.y", "cluster_index.z", "cluster_rank low", "cluster_rank high",
          "block_index.x", "block_index.y", "block_index.z", "block_rank", "next block's word", "cluster block_rank")


def linear(i, d):
    return i[0] + d[0] * (i[1] + d[1] * i[2])


def oracle():
    words, layout = [], []
    for grid, cluster in SHAPES:
        c = cluster or (1, 1, 1)
        dims = tuple(g // n for g, n in zip(grid, c))
        blocks = grid[0] * grid[1] * grid[2]
        for b in range(blocks):
            idx = (b % grid[0], b // grid[0] % grid[1], b // (grid[0] * grid[1]))
            ci = tuple(i // n for i, n in zip(idx, c))
            rank = linear(ci, dims)
            local = tuple(i % n for i, n in zip(idx, c))
            brank = linear(local, c)
            size = c[0] * c[1] * c[2]
            for t in range(THREADS):
                nxt = (brank + 1) % size
                peer = 0x40000000 | rank << 16 | nxt << 8 | (t ^ 7) if cluster else 0
                words += [*dims, dims[0] * dims[1] * dims[2], 0, *ci, rank, 0, *idx, b, peer, brank if cluster else 0]
                layout.append((grid, cluster, b, t))
    return struct.pack(f"<{len(words)}I", *words), layout


def compare(raw, want, layout, what):
    if len(raw) != len(want):
        raise ValueError(f"{what}: {len(raw)} bytes, expected {len(want)}")
    for i in range(0, len(raw), 4):
        if raw[i:i + 4] != want[i:i + 4]:
            row, field = divmod(i // 4, WORDS)
            grid, cluster, b, t = layout[row]
            got, exp = struct.unpack_from("<I", raw, i)[0], struct.unpack_from("<I", want, i)[0]
            raise ValueError(f"{what}: grid {grid} cluster {cluster} block {b} thread {t} {FIELDS[field]}: {got:#x} != {exp:#x}")


def main(exe, capture):
    want, layout = oracle()
    gb10 = Path(capture).read_bytes()
    compare(gb10, want, layout, "GB10")
    print(f"GB10: {len(gb10):,} bytes over {len(SHAPES)} launches equal the oracle")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([exe], env=env, timeout=60), gb10, layout, order)
        early = subprocess.check_output([exe, "early-read"], env=env, timeout=60)
        try:
            compare(early, gb10, layout, f"{order} early-read")
        except ValueError as exc:
            print(f"{order}: GB10 bytes matched; the peer word read before the cluster sync rejected ({exc})")
        else:
            raise ValueError(f"{order}: a read before the cluster sync went unnoticed")


if __name__ == "__main__":
    main(*sys.argv[1:])
