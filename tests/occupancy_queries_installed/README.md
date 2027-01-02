# Installed occupancy queries

`program.cu` is the unchanged source of Spark A GPU gate 2330 (CUDA 13.5.79, driver 580.196.07, GB10). It gave the 166 lines of `gb10.txt` in two runs (SHA-256
`54d3e34032d29dcf9065f9ebeb662534bd828c0405d8fb170c9fdbcad40d7fa1`). Its first run with a null output pointer, gate 2329, crashed in CUDA itself, so that case is not asked.
`gb10-2300-flags.txt` has the 121 `activeflags` lines of gate 2300 (tests/func_config_installed once merged; SHA-256 of the whole record
`27a620b1803e59cd1fc59aec35a9d452f55207fc3f31f4c6d8157c89bad06fc5`).

| Test | Lines | What a GB10 does |
|---|---|---|
| `occupancy_available_dynamic_smem_installed` | 154 | `cudaOccupancyAvailableDynamicSMemPerBlock` gives min(49,152, 102,400 / blocks in units of 128); 1 for blocks or threads below 1, threads above 1,024, more than 24 blocks or more than 48 warps |
| `occupancy_active_flags_installed` | 121 | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` with flags 0 and 1 counts blocks; flags 2, 3 and 0x80000000, block size 0 and a null count give 1 |
| `occupancy_refusals_installed` | 9 | a null function gives 98 and leaves the outputs; a successful query keeps an earlier error for `cudaGetLastError` |

`replay.cpp` asks the same questions of the installed emulator for kernels with the captured profile (`emu::EmptyKernelOccupancyBinding`: few registers, no static shared memory, the default
dynamic limit) and prints the same lines. `installed.sh BUILD CONFIG SECTION` compares one part. `replay --wrong` asks each question with one block more (or 32 threads more), and the part must then differ.
An address that is not a kernel gives 400 on a GB10. The emulator cannot tell it from a kernel without a profile, and answers both with `cudaErrorNotSupported`, as #1346 does, so those two lines are not compared.
