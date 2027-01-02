# Cluster queries of grid_group

Six launches of 32-thread blocks call `grid_group::dim_clusters`, `num_clusters`, `cluster_index` and `cluster_rank`:
five cluster launches through `cudaLaunchKernelEx` (grid 4x3x2 in clusters of 2x1x1, 2x4x2 in 1x2x2, 6x2x1 in 3x2x1,
8x1x1 in one cluster of 8, 3x3x3 in 1x1x3) and one launch without clusters (3x2x2), where every block is a cluster of
its own. In cluster launches each block also publishes a word with its cluster rank, meets its cluster with
`cluster.sync()`, and reads that word from the next block of the cluster through `map_shared_rank`.

Each thread writes 16 little-endian 32-bit words: the three cluster counts, the 64-bit cluster count, the cluster
index, the 64-bit cluster rank, the block index and rank, the peer word and the block's rank in its cluster.
`check.py` derives all 202,752 bytes independently.

## GB10 results

Spark A gpuq job 2578 compiled `fixture.cu` with CUDA 13.5.79 (`nvcc -O3 -std=c++17 -arch=sm_121a -x cu`).
`gb10.bin` (SHA-256 `c2b5dc43c0bc426363251209df42e0b210c761fbd6bd5dd458382bec55615865`) equals the oracle, and a
second run gave the same bytes.

`cg_grid_cluster_queries_gb10` replays it in ascending, descending and seeded:17 orders, and runs the CPU build that
reads the peer word without the cluster sync (`fixture early-read`), whose bytes must then differ.

## Installed replay

Configure this directory as a standalone CMake project with `CMAKE_PREFIX_PATH` set to an installed emulator prefix,
build it and run CTest.
