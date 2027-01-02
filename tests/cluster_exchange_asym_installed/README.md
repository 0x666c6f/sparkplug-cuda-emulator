# cluster_exchange_asym_installed: the 2x3x1 cluster exchange from a relocated install, under the schedule orders

`tests/cluster/gb10.json` holds a GB10's SHA-256 of `exchange 4x6x1 by 2x3x1, 32 threads`: 24 blocks in 4 clusters of 2x3x1, a shape that is not a power of two. In each of 10 rounds, every block reads a word from one block and writes a part to another, by loads and stores of 1 to 16 bytes in distributed shared memory. That is 7,680 words.

Before this folder, only the direct `cluster_gb10` test compared these words, in its own 8 orders. No installed test replays any `exchange` launch. The schedule-order folders (#1575 and batches 02-12) run only fixtures with a cluster of 1D or symmetric shape. The asymmetric DSMEM fixtures, such as `cluster_dsmem_2x3x1_xy3`, set their 4 block orders inside `check.cpp`.

`installed.py` installs and moves the package, checks it with `tools/check_core.py --package`, and builds the unchanged `../cluster/replay.cpp` and `kernels.h` against it alone. It then moves the binary and removes the trees.
- Under the 6 orders of `tests/cluster_schedule_orders/orders.py`, the launch has to have the GB10's SHA-256, with the same bytes in every order. The 6 orders are: the default, ascending/ascending, descending/descending, seeded:5/seeded:7, seeded:11/interleaved:3 and descending/interleaved:1. None of the 6 pairs is among `cluster_gb10`'s.
- **Control, 1D and out of range of the right peer:** the launch that reads one block further (`exchange 6x1x1 by 3x1x1, 64 threads, the wrong block`, which the GB10 also ran) has to match its own GB10 digest and not the right one, in every order.
- **Control, same shape and wrong peer:** in the 2x3x1 words, the records of the blocks at rel (1,0) and (0,1) of the first cluster are swapped in all 10 rounds, as if the x and y peers were exchanged. Those are ranks 1 and 2, blocks 1 and 4.
  - All 640 of their words change (2 blocks x 32 threads x 10 rounds), and no other word does.
  - The SHA-256 is no longer the GB10's.
  - Swapping back gives the GB10's bytes, and this holds in every order.

Nothing is captured again, and `gb10.json`, `replay.cpp` and `kernels.h` are unchanged.

Test: `cluster_exchange_asym_installed` (Release and Debug).
