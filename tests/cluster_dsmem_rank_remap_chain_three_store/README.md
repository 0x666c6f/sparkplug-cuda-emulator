# Three-hop cluster shared-memory store

One writer in each cluster remaps a static shared-memory inbox through
three distinct peers at cumulative rank offsets 1, 3 and 4. It writes two
rank-specific words through the third pointer and synchronizes the cluster
before every block reads back its local words. Using a single writer per
cluster leaves both intermediate inboxes and the writer's local array
available as preservation checks.

Two clusters of each shape (1x2x4, 4x2x1 and 1x3x2) yield 44 blocks,
12 destination words and 340 untouched words. The host checks every word
using grid coordinates and verifies the rank and address-space predicates
for all three pointers. The control directs each store to the second peer.
It verifies the exact alternate destinations, all words outside those
destinations, and four missed final-peer writes per shape. It must exit 1.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_chain_three_store(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
