# Shared-memory loads after an X/Y transposition

Two `2x2x2` clusters run in each of two grids, tiled first along Y and then
along Z. Readers with unequal X and Y coordinates map the middle word of
their static shared array to a peer by flipping Z. They remap that peer by
swapping its X and Y coordinates. This selects a third block for each
active reader. The diagonal readers produce no remote observations.

Across the two grids, explicit host rank tables verify 16 final payloads,
16 intermediate payloads and 64 remote guards. The final local readbacks
verify all 96 local words across the 32 blocks. The wrong-axis control
swaps X and Z on the second mapping. It must return the exact alternate
payload, preserve the other checks and exit 1 with eight final-word
mismatches per grid.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_xy_load(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
