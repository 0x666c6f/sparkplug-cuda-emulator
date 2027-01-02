# cluster_dsmem_sample_*: CUDA's distributed shared memory patterns, against a GB10

Each case is one unchanged CUDA source that nvcc builds for a GB10 (`-x cu`, sm_121a) and the host compiler builds
for the emulator, with `launch.h` in common. Every case runs cluster sizes up to 12 (non-portable), links the
emulator's race check, and fails if the check saw no shared memory access.

| Case | Pattern | Control |
| --- | --- | --- |
| histogram | The Programming Guide's cluster histogram: bins spread over the blocks, `atomicAdd` through `cluster.map_shared_rank`, `cluster.sync` | `--shifted`: every value to the next bin (exit 1) |
| reduce | A cluster-wide reduction of floats and ints, a fixed tree over ranks, one `cluster.sync` per round | `--shifted`: one round short (exit 1) |
| pipeline | A double-buffered producer/consumer ring with `barrier_arrive`/`barrier_wait`, 6 rounds | `--unsynced`: consume before the wait; the race check stops it (on a GB10 the digests differ) |
| scan | A cluster-wide inclusive scan: each rank adds the totals of the ranks before it, in rank order | `--inclusive`: adds its own total too (exit 1) |
| allgather | Every block gathers every rank of 1-D, 2-D and 3-D clusters, (4,1,1) to (2,3,2) | `--rotated`: rank r + 1 into slot r (exit 1) |

`gb10-2327-<case>.txt` is the `--capture` output of GB10 gate job 2327 (CUDA 13.5). The `_installed` test builds the
case against a relocated install, requires this output line for line with nothing on stderr, and requires the
control to fail. The largest portable cluster (8 blocks; 9 refused without cudaFuncAttributeNonPortableClusterSizeAllowed)
is in `tests/cluster/launches.txt`. The samples' occupancy query `cudaOccupancyMaxPotentialClusterSize` and the
Guide's `cg::this_grid()` are not in the emulator yet, so these sources compute what they would give.
