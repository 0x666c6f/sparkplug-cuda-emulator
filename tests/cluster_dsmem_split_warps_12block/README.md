# The split cluster barrier with 4 warps per block in 12-block clusters

In 2 clusters of 12 blocks of 128 threads, warp w of rank r:
1. stores 32 words into the shared memory of rank (r + 1 + w) mod 12;
2. arrives with `__cluster_barrier_arrive()`, which releases the stores;
3. adds up its own block's words;
4. waits with `__cluster_barrier_wait()`;
5. reads the words that arrived.

The warps arrive in reverse order. The test checks 3,072 received words and 96 local sums.

**Control (`--relaxed`, emulator only):** it arrives with `__cluster_barrier_arrive_relaxed()` and no fence. The emulator's race check, linked as `cuda_emulator::races`, then stops the launch. So does an emulator whose `__cluster_barrier_arrive` is relaxed.

GB10: sm_121a emits `barrier.cluster.arrive` and `barrier.cluster.wait`. Gate 2318 gave `gb10-2318.txt`. `check.cpp` builds unchanged for both sides.
