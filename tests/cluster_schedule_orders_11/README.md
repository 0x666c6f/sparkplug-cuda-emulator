# cluster_schedule_orders_11: cluster_dims_basic_launch under the emulator's block and warp orders, against a GB10

`tests/cluster_dims_basic_launch` launches six `__cluster_dims__` kernels with `cudaLaunchKernel`. In each one, every
block reads its next rank's shared word through `__cluster_map_shared_rank` after the cluster barrier, and 3 launches are
refused with 912. No test ran it under another `CUDA_EMU_BLOCK_ORDER` or `CUDA_EMU_WARP_ORDER`. Here each of its 8 cases
runs under 6 orders:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

Under every order `CASE --capture` has to have the SHA-256 of `gb10-2453-CASE.txt`, with exit status 0 and an empty
stderr. The fixture's own `replay.py` has to pass under the same order, with its changed-launch-status guard and its
`--wrong-peer` control: a running case fails as on the GB10, and a refused case stays refused. `gb10.json` pins the
SHA-256 of the 8 committed captures of GB10 gate 2453 and of `check.cpp`. On a mismatch the test prints
`GB10 mismatch: expected=<sha256> observed=<sha256>`.

`cluster_schedule_orders_11_control` runs `cluster_schedule_orders_09`'s ticket kernel, whose results have to differ
between the orders. `cluster_schedule_orders_11_installed` builds the fixture and that control against a relocated
install and runs them all the same way.
