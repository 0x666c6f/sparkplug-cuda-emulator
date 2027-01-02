# `<cuda/memory_resource>` of 0 bytes, with the answers of a GB10

`zero.cu` asks the legacy resources of CCCL 3.5.0 for 0 bytes, in two rounds with fresh resources:

- **Managed memory, global and attached to the host:** `allocate_sync(0)` throws `cuda::cuda_error` with status 1, "invalid argument(1): Failed to allocate managed memory". `cudaPeekAtLastError` and `cudaGetLastError` stay 0 afterwards.
- **Pinned memory:** `allocate_sync(0)` returns null with no exception, and `deallocate_sync` of that null leaves no error.
- **Alignment 3 with 0 bytes:** both resources throw `std::invalid_argument` before the driver is called.
- **Allocations of 1000 ints before and after**, pinned and managed: 256-aligned, with the right sums, the managed one after a kernel started with `cuda::launch`. So a failure leaves no lasting effect.

A message is written without the file and line in front of it, which name the toolkit's header on the GB10 and a preprocessed file in the emulator.

- **GB10:** `gb10.txt` has 23 lines. gpuq gate job 3447 ran the same cases, and job 3459 ran this `zero.cu`; both gave these lines in both rounds. `check.py` fixes the SHA-256 of `gb10.txt`.
- **Control:** `-DFAULT_STATUS` asks the managed resource for 1 byte where 0 is asked, so it gets memory where the GB10 gets status 1, and misses.
- For a GB10: `gb10-probe ... zero.cu -- /dev/null OUT`, then compare OUT with `gb10.txt`.

CTest, through `tests/libcudacxx_replay.py`:

- `libcudacxx_memory_resource_zero_replay` holds the answers to `gb10.txt`.
- `libcudacxx_memory_resource_zero_faults` requires `-DFAULT_STATUS` to miss.
- `libcudacxx_memory_resource_zero_installed` does what replay does from the package of a build that was moved.

They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, as hosted CI does.
