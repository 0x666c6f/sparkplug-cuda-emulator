# The installed runtime's last error and device queries by CUDA's names

Before this, the installed library had no `cudaGetLastError`, `cudaPeekAtLastError`, `cudaDeviceGetAttribute` or `cudaGetDeviceProperties`. Only the
opt-in headers `emu/last_error.h` and `emu/device_names.h` had them, as inline C++, so unchanged C or C++ host code that links the library could not call them.
The library now exports all four with C linkage, and `driver_types.h` has CUDA 13.5's `enum cudaDeviceAttr` and `struct cudaDeviceProp`. The opt-in
`device_names.h` keeps its own header-only answers (the same GB10 values) by renaming the two query names where it is included.

| Test | What it checks, against GB10 records already in the tree |
|---|---|
| `runtime_device_queries_installed` | the unchanged GB10 probe of tests/device_queries, built by CUDA's names against the installed package: the whole 1,008-byte property object, the attribute sweep and the errors, with its checker's three seeded faults |
| `runtime_query_symbols_installed` | a C11 object references the four names, the installed archive defines them, and none of the opt-in names leak in |
| `runtime_device_prop_layout_installed` | from C: the size and alignment of `struct cudaDeviceProp`, seven field offsets and values, and three attributes (tests/device_queries/gb10.txt) |
| `runtime_device_query_errors_installed` | from C: device 1 gives 101, which `cudaGetLastError` takes once; an attribute of 200 gives 1, and device -1 gives 101; a successful query keeps an earlier error (tests/device_names/gb10.txt) |
| `runtime_last_error_exported_installed` | from C: `cudaSetDevice(1)` gives 101 and leaves it for `cudaGetLastError` (GPU gate 2405, `gb10-2405-set-device.txt`); `cudaPeekAtLastError` keeps it |

`consumer.c --wrong` asks device 0 instead of 1, attribute 11 instead of 10, and has no failure before the last query; each part must then differ.
