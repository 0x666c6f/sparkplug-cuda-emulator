# Runtime memory edge cases on the installed runtime against a GB10, part 3

`program.cu` is the unchanged host program that ran on a GB10 (CUDA 13.5, driver 580.196.07, GPU gates 2734 and 2742). Each ran it twice with the same output, `gb10.txt`, 36 lines.
Each test installs the package to a relocated folder, builds `program.cu` against it as C++, and compares one part of the output with `gb10.txt`, line for line. Each call is in its own statement, and no address is printed.

| Test | Part | What it covers |
|---|---|---|
| `runtime_memory_calls_in_callback_installed` | `callback3` | cudaMallocPitch, cudaMallocHost, cudaHostAlloc, cudaMemGetInfo, cudaPointerGetAttributes, cudaMemset2D and cudaMemcpy2D inside a host callback give 800, and the thread that synchronizes does not see those errors |
| `runtime_memory_calls_beside_capture_installed` | `capture3` | The five calls beside a global, thread-local and relaxed recording: the three allocations end global and thread-local recordings with 900, cudaMemGetInfo and cudaPointerGetAttributes do not |
| `runtime_pinned_memory_misuse_installed` | `host3` | cudaFreeHost of an interior pointer and twice, cudaHostGetFlags of an interior pointer, the device pointer of mapped memory and its attributes, and a 2D copy out of registered heap memory |
| `runtime_pointer_attributes_after_reset_installed` | `reset3` | cudaPointerGetAttributes of device and managed memory after cudaDeviceReset, and cudaMemGetInfo |

The emulator used to let the errors of a host callback's calls reach the last error of the thread that synchronized: 800 after cudaStreamSynchronize where a GB10 has 0. emu/runtime_core.cpp's CallbackGuard now keeps the caller's last error and gives the callback its own.

Not compared, with the owner of each in the backlog (runtime core, lane 6):
- `host3 device pointer flags 1`: a GB10's cudaHostGetDevicePointer with flags 1 writes null to its output; the emulator leaves the output.
- `reset3 attributes pinned`: on a GB10, cudaDeviceReset frees pinned memory, whose attributes are then those of unregistered memory; the emulator keeps it.

`program.cu --wrong` changes one call in each part, and each test then requires its part to differ.
