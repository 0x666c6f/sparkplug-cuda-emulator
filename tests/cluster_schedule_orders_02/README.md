# cluster_schedule_orders_02: 8 more cluster fixtures under the emulator's block and warp orders, against a GB10

The second batch for EMU-CLUSTER-GAP-REMEASURE-02 rank 1: cluster tests that never ran under another
`CUDA_EMU_BLOCK_ORDER` or `CUDA_EMU_WARP_ORDER`. The 8 fixtures are the rank-remapped atomicSub/atomicAdd,
atomicMin/atomicMax, atomicInc/atomicDec, float and double atomicAdd, atomicExch, 16-bit atomicCAS and 64-bit
and/or/xor atomics, and the relaxed arrive with `__threadfence_cluster` in 12-block clusters. Each runs under 6
orders:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

Under every order its `--capture` output has to have the SHA-256 in `gb10.json`, with exit status 0 and the same
stderr. No new gate is needed for the fixtures: each digest is of the stdout of the `--capture` run of an existing
GB10 gate job (2306, 2268, 2270, 2303, 2267, 2318, 2282, 2310), whose frozen source is the fixture's committed
check.cpp, byte for byte.

`control.cpp` gives tickets in the order the blocks of a cluster of 4 arrive at rank 0's counter. The emulator's
orders give different tickets, and `cluster_schedule_orders_02_control` requires at least 2 different results.
On the GB10 (gate 2585) the 20 runs gave the same tickets, which are not in the order of the blocks. CUDA promises
no order, so they are not a golden.

`cluster_schedule_orders_02_installed` builds the 8 fixtures and the control against a relocated install and runs
them all the same way.
