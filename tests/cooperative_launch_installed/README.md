# cudaLaunchCooperativeKernel on the installed runtime

`program.cu` is the unchanged source of Spark A GPU gate 2359 (CUDA 13.5.79, driver 580.196.07, GB10). Two runs gave the same 21 lines of `gb10.txt` (SHA-256
`5e84392115f2a899944ea517f8832555c323eccd4e992e64f0000e31ce8cb4d5`).

| Test | Lines | What a GB10 does |
|---|---|---|
| `cooperative_launch_grid_sync_installed` | 8 | grids of 1, 2, 5 and 2 x 3 x 2 blocks of 32 and 96 threads: each thread writes its word, the grid syncs, and each reads its mirror's word |
| `cooperative_launch_too_large_installed` | 3 | one block more than fit at once (1,153 of 32 threads, 289 of 256), or 49,153 bytes of shared memory, gives 720 |
| `cooperative_launch_invalid_config_installed` | 3 | 1,025 threads, an empty block or an empty grid give 1 |
| `cooperative_launch_refusals_installed` | 2 | a null function gives 98, an address that is no kernel 400 |
| `cooperative_launch_last_error_installed` | 2 | a successful launch keeps an earlier error for `cudaGetLastError`; the C++ form for a kernel by its type launches |

`replay.cpp` runs the same launches on the installed emulator. A kernel is a host entry bound by `emu::bind_cooperative_launch`, which the C++ form does by itself. `installed.sh BUILD CONFIG SECTION`
compares one part. `replay --wrong` changes each part (the mirror reads its own word, one block fewer, 1,024 threads, a kernel for the refused functions, no failing launch before) and the part must then differ.
The replay's kernel takes its grid rank and sync from `emu::B` and `emu::grid_sync`, because the installed `cooperative_groups.h` has no `grid_group` yet. The `cudaDevAttrCooperativeLaunch` line (1) is not compared, because the installed C API has no `cudaDeviceGetAttribute` yet.

Not covered, and failing closed: the largest grids that a GB10 runs (1,152 blocks of 32 threads, 288 of 256). The emulator runs at most 256 blocks side by side, so it returns `cudaErrorNotSupported`.
A grid above 48 blocks of a kernel without an occupancy profile (`emu::EmptyKernelOccupancyBinding`) does the same, since its registers are not known.
