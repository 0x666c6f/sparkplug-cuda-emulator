# Multi-axis incompatible regular cluster grid-attribute fixture

CPU-first standalone fixture (`cluster_launch_grid_attribute_multiaxis`) and relocated installed-package consumer (`cluster_launch_grid_attribute_multiaxis_installed`) verifying `cudaLaunchKernelEx` when TWO grid axes at once (X+Y, X+Z, Y+Z) are incompatible with a regular `2x2x2` cluster shape, paired with an adjacent valid 3D control (`4x4x2 / 2x2x2`, matching retained `tests/cluster/gb10.json`).

## Coverage
- **3 two-axis refusals:** `3x3x2 / 2x2x2` (X+Y), `3x2x3 / 2x2x2` (X+Z), and `2x3x3 / 2x2x2` (Y+Z) -> exact refusal diagnostic, `0` leaked callbacks, untouched buffers and sentinel guards.
- **1 adjacent valid 3D control:** `4x4x2 / 2x2x2` -> `rc == 0`, exact 32 block / 1024 thread callbacks, exact 3D cluster geometry/ranks/peer DSMEM exchange, untouched guards.
- **Wrong control (`--wrong-multiaxis-control`):** expects `2x3x3 / 2x2x2` to succeed and must fail non-zero.

## GB10
The same check.cpp builds with nvcc for a GB10. With --capture it runs the valid launches only and prints one line
per block before its summary; the refusals abort the emulator's process, so they run only in the plain emulator
run. gb10-2730.txt is what GB10 gate 2730 printed for the unchanged file, the same in 5 runs, and the emulator
prints it byte for byte; tests/cluster_schedule_orders_07 holds it to that under 6 block and warp orders.
