# Shared-memory stores after an X/Z transposition

Two `2x2x2` clusters run in each of two grids, tiled first along X and then
along Z. One writer in each cluster maps its static inbox to a peer by
flipping Y, remaps that peer by transposing X and Z, and stores two words.
The host checks the destination using fixed rank tables and verifies all
eight words in every block after the cluster barrier.

The grids cover 32 blocks, 8 exact destination writes and 248 untouched
words, including both intermediate inboxes and the writers' guards. The
control cycles the intermediate coordinates from XYZ to YZX. It must
confirm the exact alternate writes, leave all other words intact and
exit 1 for the four missed destination writes in each grid.

Run with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_axis_store(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
