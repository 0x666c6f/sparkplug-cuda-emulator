# Host-side error text and the last error, on the installed runtime

`program.cu` is the unchanged source of Spark A GPU gate 2395 (CUDA 13.5.79, driver 580.196.07, GB10), and `codes.h` lists the 139 values of `enum cudaError` in CUDA 13.5's
`driver_types.h` and 14 values it does not declare. Two runs gave the same 158 lines of `gb10.txt` (SHA-256 `9cac28368f79ab40a0ab944d570b3153fe99a15d286d0a1074e24ce41a4a38e7`).
tests/device_error_text covers the same calls in device code (GB10 job 475). This covers the host side, which was so far only compared with itself.

| Test | Lines | What a GB10 does |
|---|---|---|
| `host_error_name_installed` | 139 | `cudaGetErrorName` of every declared value |
| `host_error_string_installed` | 139 | `cudaGetErrorString` of every declared value |
| `host_error_undeclared_installed` | 14 | both give "unrecognized error code" for -1, 40, 47, 48, 99, 123, 698, 820, 1000, 9999, 10001, 12345, INT_MAX and INT_MIN |
| `last_error_latest_failure_installed` | 2 | after two failing calls, `cudaPeekAtLastError` and `cudaGetLastError` give the later one (a launch of 1,025 threads gives 1, an allocation of 2^62 bytes 2), and then 0 |
| `last_error_success_keeps_installed` | 3 | a successful call or an error-text query after a failure keeps the failure; the text queries set none |

`replay.cpp` makes the same host calls on the installed emulator (the launch is `cudaLaunchKernel` of a kernel bound with `emu::bind_basic_launch`). `installed.sh BUILD CONFIG SECTION`
compares one part with `gb10.txt`. `replay --wrong` (the next value's text, the value below for undeclared ones, a valid launch and allocation) must then differ in every part.
