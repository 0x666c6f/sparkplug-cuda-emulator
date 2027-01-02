# `<cuda/memory_resource>` used directly

`resource.cu` calls the synchronous resources of CCCL 3.5.0 itself, not through `cuda::make_buffer` as `tests/cuda_cxx/program.cu` does:

- `legacy_pinned_memory_resource` and `legacy_managed_memory_resource`: `allocate_sync` and `deallocate_sync`, 256-byte default alignment, the data written and read back, and for managed memory a kernel started with `cuda::launch` that adds to it.
- The alignment rule of both: alignments that divide 256 (`default_cuda_malloc_alignment`: 1, 2, 16, 128, 256) are accepted, and 3, 48, 512 and 4096 throw `std::invalid_argument`.
- Equality: two pinned resources are equal, two managed resources with the same flags are equal, and one with `cudaMemAttachHost` is not. `cuda::has_property` of `host_accessible` and `device_accessible`.
- `cuda::mr::synchronous_resource_ref<host_accessible>`: references compare as their resources, and an allocation through a reference.

`expected.txt` holds the 33 lines, which are what CCCL 3.5.0 documents. CPU only: nothing here is held to a GB10, and a 0-byte allocation, whose result the driver defines, is left out.

- **Controls:** `-DFAULT_ALIGNMENT` asks for 512 where 128 is asked, so both resources miss on that line. `-DFAULT_RESOURCE` binds the second reference to the managed resource, so the reference equality misses.

CTest, through `tests/libcudacxx_replay.py`:

- `libcudacxx_memory_resource_sync_replay` requires the 33 lines.
- `libcudacxx_memory_resource_sync_faults` requires each control to miss.
- `libcudacxx_memory_resource_sync_installed` does what replay does from the package of a build that was moved.

They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, as hosted CI does.
