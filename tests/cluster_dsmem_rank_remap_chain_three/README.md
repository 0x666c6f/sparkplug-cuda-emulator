# Three-hop cluster shared-memory load

This CPU fixture maps a pointer to the middle word of a static shared array
through three distinct peers. Starting at the reader's rank, the hops advance
by 1, 2 and 1 ranks modulo cluster size. The host checks the sampled words
using grid coordinates and the cumulative offsets 1, 3 and 4.

The 1x2x4, 4x2x1 and 1x3x2 cluster shapes run two clusters each. The 44
blocks check 44 final payloads, 88 intermediate payloads, 264 remote guard
words and 132 local words after the read phase. Each payload identifies its
block across the grid. The guards identify which side of the payload was read.

The relocated package test runs the same fixture after moving the installed
package and the downstream executable. Its control reads the middle hop as
the final peer and verifies the exact alternate peer values. It must exit 1
with 16, 16 and 12 final-payload mismatches respectively. The other observations
must still match. Error exit 2 indicates a launch, mapping or data integrity
failure.

Run the fixture with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_chain_three(_installed)?$'

The same check.cpp builds with nvcc for a GB10. With --capture it prints one line per block
before its summary. gb10-2639.txt is what GB10 gate 2639 printed for the unchanged file, the same in 5 runs.
The emulator prints it byte for byte, and tests/cluster_schedule_orders_05 holds it to that under 6 block and
warp orders. On the GB10 the control gave exit 1 with the same FAIL counts.
