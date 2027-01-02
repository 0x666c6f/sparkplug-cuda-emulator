# Sparse asynchronous atomic-reference reduction store

Spark A GB10 job 820 captured the CUDA 13.5 public `reduce_store_async`
overload taking `const cuda::atomic_ref<unsigned, cuda::thread_scope_device>&`.
Four sparse groups store bitwise OR results of 0x81008021, 0x40001002,
0x20000000 and 0x00000101.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, build this
directory and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The misdirected store leaves
the first destination at its seed of 11 and writes 0x81008021 to its
alternate. All other destination and guard words match the normal capture.

SHA-256 for the normal capture is
`98182329f4f3bd89d0c0e55d86366dd7ab20d47a88d697c3480e50beedb1061d`
and for the control it is
`2f6e8b8189c06b05c40da1df5ecd3da8a121c5b096958aa7cb96b63e3e9d6f40`.
