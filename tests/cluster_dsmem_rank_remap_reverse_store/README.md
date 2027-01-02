# Reverse rank permutation for a shared-memory store

One writer per cluster rotates the shared-memory pointer's destination
rank by two, then reflects that intermediate rank around the cluster
midpoint. The writer stores two words through the second pointer. After
a cluster barrier, every block reads all eight words from its own array.
The host works backward from each destination rank to its sender and
checks the entire readback.

Two clusters of each shape (1x2x4, 4x2x1 and 1x3x2) yield 44 blocks,
12 exact destination writes and 340 untouched words. The intermediate
inboxes, writer arrays and adjacent guards retain their original values.
The forward control replaces the reflection with another rotation by
two and must exit 1. The test verifies the exact alternate writes, four
missed reverse destinations per shape, and all other words.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_reverse_store(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
