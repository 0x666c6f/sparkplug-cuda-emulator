# Shared-memory stores after an X/Y transposition

Two `2x2x2` clusters run in each of two grids, tiled first along Y and then
along Z. One writer in each cluster maps its static inbox to a peer by
flipping Z, remaps the resulting address by swapping X and Y, and stores
two words through the second mapping. The host checks fixed destination
ranks and reads back every word after the cluster barrier.

The grids cover 32 blocks, eight exact stores and 248 untouched words.
The wrong-axis control swaps X and Z in the second mapping and verifies
the exact alternate writes and four missed destination words per grid.
The intermediate inboxes, writer arrays, adjacent guards and other words
outside each route's destinations must remain intact.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_xy_store(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
