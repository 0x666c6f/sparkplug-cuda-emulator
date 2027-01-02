# cluster_schedule_orders_12: cluster_driver_preferred_dim under the emulator's block and warp orders, against a GB10

`tests/cluster_driver_preferred_dim` passes 20 launch configurations with CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
to cuOccupancyMaxPotentialClusterSize, cuOccupancyMaxActiveClusters and cuLaunchKernelEx (then cuCtxSynchronize); 13
launches run, and 7 are refused with 912. No test ran it under another `CUDA_EMU_BLOCK_ORDER` or
`CUDA_EMU_WARP_ORDER`. Here it runs under 6 orders:

- the default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

Under every order the probe's stdout has to have the SHA-256 of `gb10-2485.txt`, with exit status 0 and an empty stderr.
The fixture's own `replay.py` has to pass under the same order, with its 21-line, 7-refusal and changed-status guards.
`gb10.json` pins the SHA-256 of the committed capture of GB10 gate 2485 and of `probe.cpp`. On a mismatch the test
prints `GB10 mismatch: expected=<sha256> observed=<sha256>`. The kernel is empty, so what the orders can change here
is the launch and synchronization path, not data. No answer, status or last error may change.

`cluster_schedule_orders_12_control` runs `cluster_schedule_orders_09`'s ticket kernel, whose results have to differ
between the orders. `cluster_schedule_orders_12_installed` builds the probe and that control against a relocated
install and runs them the same way.
