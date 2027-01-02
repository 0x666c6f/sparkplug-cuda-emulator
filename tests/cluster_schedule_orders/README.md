# cluster_schedule_orders: cluster fixtures under the emulator's block and warp orders, against a GB10

Lane 12's target includes the emulator's schedule enumeration. On main f293a10f, 77 of the 125 cluster test folders
(154 tests) never ran under another `CUDA_EMU_BLOCK_ORDER` or `CUDA_EMU_WARP_ORDER` (EMU-CLUSTER-GAP-REMEASURE-02).
This folder runs 12 of the distributed shared memory fixtures under 6 orders:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

The fixtures are the 5 samples, the 12-block shapes, widths, split warps, rank matrix, multicast and rank remap,
and the rank-remapped 32/64-bit atomicCAS. Under every order, a fixture's `--capture` output has to have the SHA-256
that its program printed on a GB10, with exit status 0 and the same stderr.

`gb10.json`: GB10 gate jobs 2540 (the 10 dual-build sources, unchanged) and 2543 (the adapted capture.cu of
cluster_dsmem_rank_remap_12block and cluster_dsmem_rank_remap_atomic_cas). Each source ran 5 times with identical
output.

`control.cpp` makes the schedule visible. In clusters of 4, every block CASes its number into rank 0's shared word,
and the winners are written out. On the emulator, the orders give different winners, and
`cluster_schedule_orders_control` requires at least 2 different results. On the GB10, rank 0 won in all 16
clusters in each of 20 runs. CUDA promises no order, so the GB10's result is not a golden for the control.
