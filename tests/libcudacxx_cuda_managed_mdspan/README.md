# `cuda::managed_mdspan` with `layout_stride` in a kernel and on the host, and the address space of memory, with the answers of a GB10

`managed.cu` puts a `cuda::managed_mdspan<uint32_t, dextents<int, 2>, layout_stride>` on memory from `cudaMallocManaged`, for 8 cases of extents and strides given by `check.py --inputs`:
- rows first, columns first, rows or columns with gaps, and extents of one;
- always a unique layout, as `layout_stride` requires, and unique with the strides swapped too.

For each case it records:
- the extents, the strides, `required_span_size`, `size`, `is_unique`, `is_exhaustive` and `is_strided`;
- in a kernel, each element read through the view and the offset its mapping gives; the kernel then changes each element in place;
- on the host, through the same view, each element, then every word of the buffer.

Last, it records `cuda::is_managed`, `cuda::is_host_accessible` and `cuda::is_device_accessible` (from `<cuda/memory>`) for managed, device, plain `malloc` and pinned host memory.

- **GB10:** gates 3982 and 3983, CUDA 13.5, twice the same, every byte. `gb10.txt` has the SHA-256 of the case words and the 12 words of the address space. They are managed 1 1 1, device 0 0 1, malloc 0 1 0 and pinned 0 1 1: on the GB10, plain `malloc` memory is not device accessible by this test.
- **Python:** every case word is what the layout gives, computed from the strides. Only the address space has no other reference than the GB10.
- **Compile time, with nvcc and here:** the accessor traits (`is_managed_accessor_v`, `is_device_accessor_v`, `is_host_accessor_v`, `is_host_device_managed_accessor_v`) and `is_host_accessible_v`/`is_device_accessible_v` of the accessors and of `cuda::std::mdspan`. CCCL 3.5 declares the last two for `cuda::std::mdspan` and for the accessors only, so they are false for the classes `managed_mdspan`, `device_mdspan` and `host_mdspan`, which derive from `cuda::std::mdspan`. `managed.cu` asserts that, as CUDA 13.5 gives it.
- **Control `-DFAULT_TRANSPOSE`** swaps the two strides, and misses.
- Not here: the debug checks of the accessors (`_CCCL_ASSERT` of a pointer that is not managed), and the DLPack conversions.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a managed.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_managed_mdspan_replay` holds the answers to gb10.txt, `libcudacxx_cuda_managed_mdspan_faults` builds the program with -DFAULT_TRANSPOSE and requires that it misses them, and `libcudacxx_cuda_managed_mdspan_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
