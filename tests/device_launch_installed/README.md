# Device-side launch on the installed runtime

`program.cu` is the unchanged source of Spark A GPU gate 2345 (CUDA 13.5.79, driver 580.196.07, GB10), built with `nvcc -std=c++17 -arch=sm_121a -rdc=true ... -lcudadevrt`.
Two runs gave the same 13 lines of `gb10.txt` (SHA-256 `00ed87fbc14f16aedd3c926c2d385585547c16bd6647fe9fc913575615c90f33`).
A parent kernel takes a buffer with `cudaGetParameterBuffer`, submits a child grid with `cudaLaunchDevice`, and reads `cudaPeekAtLastError` and `cudaGetLastError` before and after.
(Gate 2343 passed `cudaStreamFireAndForget` in every mode, and a GB10 refused all six; that is now mode 5.)

| Test | Lines | What a GB10 does |
|---|---|---|
| `device_launch_refusals_installed` | 10 | 1,025 threads, an empty grid and 2,048 threads give 9. The tail-launch and fire-and-forget streams outside a device graph give 1. The error is the GPU thread's: peek and last read it, the next last reads 0. No child runs, and the host sees no error |
| `device_parameter_buffer_installed` | 6 | the buffer is there and 64-byte aligned, in every mode |
| `device_last_error_isolation_installed` | 1 | after a host error, the kernel's `cudaPeekAtLastError` and `cudaGetLastError` read 0: the device error is not the host's |

`replay.cpp` is the same parent kernel on the installed emulator, and `installed.sh BUILD CONFIG SECTION` compares one part of `gb10.txt`. Each part also runs `replay --wrong`
(1,024 threads in mode 1, the buffer read 4 bytes off, the kernel reading the host thread's error) and must then differ.

Not covered, and failing closed: a child grid that a GB10 runs (mode 0). The emulator cannot run a grid while its parent runs, so `cudaLaunchDevice` gives `cudaErrorNotSupported` and says so on stderr; the test checks that message.
A GB10 (sm_121) has no device-side `cudaDeviceSynchronize`: nvcc 13.5 rejects `device-synchronize.cu` (`device-synchronize-nvcc.txt`).
