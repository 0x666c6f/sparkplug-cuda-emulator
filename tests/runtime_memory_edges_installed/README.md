# Runtime memory edge cases on the installed runtime, against a GB10

`program.cu` is the unchanged host program that ran on a GB10 (CUDA 13.5, driver 580.196.07, GPU gates 2516 to 2521). Each gate ran it twice, and both runs gave the same output, `gb10.txt`, 152 lines.
Each test installs the package to a relocated folder, builds `program.cu` against it as C++, and compares one part of the output with `gb10.txt`, line for line.
No address is printed: pointers are shown relative to their allocation, and memory contents as an FNV-1a digest of the whole buffer, padding included.

| Test | Part | What it covers |
|---|---|---|
| `runtime_malloc_pitch_edges_installed` | `pitch` | `cudaMallocPitch` for widths 0 to 4096 and heights 0 to 3, null outputs, and sizes that wrap or run out of memory |
| `runtime_memcpy2d_edges_installed` | `copy2d` | `cudaMemcpy2D` with pitches below the width, empty extents, invalid and default kinds, null pointers, and host-to-host and device-to-device copies with the bytes they leave |
| `runtime_memset2d_edges_installed` | `set2d` | `cudaMemset2D` values above a byte, empty extents, pitches below the width, part of the rows, and null pointers |
| `runtime_memset3d_edges_installed` | `set3d` | `cudaMemset3D` with each empty dimension, pitches 0 and below the width, rows past the pitch, and null pointers |
| `runtime_memcpy3d_edges_installed` | `copy3d` | `cudaMemcpy3D` with positions, empty extents, a source pitch below the width, an invalid and the default kind, and no source, no destination or no parameters |
| `runtime_mem_get_info_installed` | `info` | `cudaMemGetInfo` total, and each output left null |
| `runtime_pointer_attributes_kinds_installed` | `attributes` | `cudaPointerGetAttributes` for device, pitched, managed, pinned, mapped, write-combined, registered, heap and stack memory, interior pointers, freed memory, and null |
| `runtime_host_alloc_flags_installed` | `host` | `cudaHostAlloc` flags 0 to 16 and the top bit, with `cudaHostGetFlags` and `cudaHostGetDevicePointer` of each, `cudaMallocHost` sizes 0 to 2^64 - 1, and `cudaFreeHost` and `cudaFree` of the wrong kind of memory |

The GB10 keeps `cudaHostAllocPortable` in what `cudaHostGetFlags` gives back for pinned memory (flags 1 give 3, flags 5 give 7). `cuMemHostGetFlags` leaves Portable out, as `tests/runtime_api/gb10_golden_mem_advice_ptr_pool.txt` shows, so only the runtime keeps it.

`program.cu --wrong` changes one size, pitch, value, position or flag in each part, and in the `info` part it holds 1 MiB. Each test then requires its part to differ.
