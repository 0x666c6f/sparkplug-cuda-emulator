# Noncubic unequal-Y/Z cluster grid-incompatibility fixture

CPU-first standalone fixture (`cluster_launch_grid_incompatible_yz_noncubic`) and relocated installed-package consumer (`cluster_launch_grid_incompatible_yz_noncubic_installed`) verifying `cudaLaunchKernelEx` for noncubic cluster shapes with unequal Y and Z dimensions (`1x2x4` and `1x4x2`) where ONLY Y and Z fail grid divisibility (X stays valid), paired with valid noncubic neighbors.

## Coverage
- **2 noncubic unequal-Y/Z refusals:** `2x3x5 / 1x2x4` and `2x5x3 / 1x4x2` -> exact refusal diagnostic, untouched dispatch marker (`0xC0FFEE42`), `0` callbacks, untouched sentinel guards and output words.
- **2 valid noncubic neighbors:** `2x4x4 / 1x2x4` and `2x4x4 / 1x4x2` -> `rc == 0`, exact 32 block / 1024 thread callbacks, exact noncubic 3D geometry/ranks/peer DSMEM exchange, untouched guards.
- **4 shapes that tell Y from Z:** `2x4x2 / 1x2x4` (Z alone fails) and `2x2x4 / 1x4x2` (Y alone fails) are refused, `2x2x4 / 1x2x4` and `2x4x2 / 1x4x2` run. A check that takes Y for Z, or looks at one of them only, fails here. These four have no GB10 capture; job 1287 has the four above.
- **Wrong control (`--wrong-noncubic-yz-control`):** expects `2x3x5 / 1x2x4` to succeed and must fail non-zero.

## GB10
The same check.cpp builds with nvcc for a GB10. With --capture it runs the valid launches only and prints one line
per block before its summary; the refusals abort the emulator's process, so they run only in the plain emulator
run. gb10-2730.txt is what GB10 gate 2730 printed for the unchanged file, the same in 5 runs, and the emulator
prints it byte for byte; tests/cluster_schedule_orders_07 holds it to that under 6 block and warp orders.
