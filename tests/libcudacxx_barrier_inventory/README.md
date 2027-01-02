# The declarations of `cuda::barrier` and `cuda::memcpy_async`, as CUDA 13.5 has them

`inventory.cpp` names every public form of `cuda::barrier`, `cuda::std::barrier` and `cuda::memcpy_async` of CUDA 13.5: the barrier and pipeline overloads with implicit and explicit completion, `cuda::aligned_size_t`, the arrival tokens, and the SM90 `cuda::device::barrier_*` and `memcpy_async_tx` functions.

- **Emulator:** it compiles with g++ behind the emulator's headers and the memcpy_async overlay of tests/libcudacxx_memcpy_async_barrier, which runs these copies against GB10 job 480.
- **nvcc:** where nvcc is found, it compiles for `sm_121a` too. The hosted CPU workflow has no nvcc, and runs the emulator part and the controls only.
- **Controls:** 7 wrong uses, such as `wait_parity` of a barrier with a completion function, an `aligned_size_t` below `alignof(T)` or a type that is not trivially copyable, must not compile, each with CUDA's own message.
- This test checks declarations, not results: the results are those of tests/libcudacxx_memcpy_async_barrier.

CTest: `libcudacxx_barrier_inventory`. It needs libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
