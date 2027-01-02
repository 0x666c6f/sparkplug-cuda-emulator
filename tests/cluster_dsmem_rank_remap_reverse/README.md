# Reverse rank permutation for a chained shared-memory load

Each block starts with a pointer to the middle word of its static shared
array. The first mapping rotates the rank by two. The second mapping reflects
the first peer's rank around the cluster midpoint. Both peers are remote
and distinct. The host checks the final rank using explicit tables for
six- and eight-block clusters.

Two clusters of each shape (1x2x4, 4x2x1 and 1x3x2) yield 44 final payloads,
44 intermediate payloads, 176 remote guard words and 132 final local words.
Checking every local array after both reads also verifies that the peer
inboxes and guards kept their original values.

The forward control changes the second mapping to another rotation by two.
The final load must return the exact forward peer's word and the comparison
must reject it with exit 1 and 16, 16 and 12 final payload mismatches. All
intermediate samples, guards and local readbacks must still pass.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_reverse(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
