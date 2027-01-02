# cluster_exchange_3d_installed: the 2x2x2 cluster exchange from a relocated install, under the schedule orders

`tests/cluster/gb10.json` holds a GB10's SHA-256 of `exchange 4x2x4 by 2x2x2, 96 threads` (30,720 words): 32 blocks of 3 warps, in 4 clusters of 2x2x2. In each of 10 rounds, with steps 1 to 10, every block reads a word from rank `(r + step) % 8` and writes a part to rank `(r - step) % 8`, by loads and stores of 1 to 16 bytes in distributed shared memory. So every block reaches each of its 7 peers, including those across the z planes (step 4 goes from rank r to r ^ 4 in the other z plane).

Before this folder, only the direct `cluster_gb10` test compared these words, in its own 8 orders. No installed test and no schedule-order folder replays it, and it is the only retained exchange with a z axis.

`installed.py` installs and moves the package, checks it with `tools/check_core.py --package`, and builds the unchanged `../cluster/replay.cpp` and `kernels.h` against it alone. It then moves the binary and removes the trees.
- Under the 6 orders of `tests/cluster_schedule_orders/orders.py`, the launch has to have the GB10's SHA-256, with the same bytes in every order.
- **Control, same shape and wrong z peer:** the records of the blocks at rel (0,0,0) and (0,0,1) of the first cluster (ranks 0 and 4, blocks 0 and 8) are swapped in all 10 rounds, as if the z planes were exchanged.
  - All 1,920 of their words change (2 blocks x 96 threads x 10 rounds), and no other word does.
  - The SHA-256 is no longer the GB10's.
  - Swapping back gives the GB10's bytes, and this holds in every order.
- **Control, 1D:** the GB10's wrong-block launch (`exchange 6x1x1 by 3x1x1, 64 threads, the wrong block`) has to match its own digest and not the right one.

Nothing is captured again, and `gb10.json`, `replay.cpp` and `kernels.h` are unchanged. The 2x3x1 case is a separate folder (`cluster_exchange_asym_installed`).

Test: `cluster_exchange_3d_installed` (Release and Debug).
