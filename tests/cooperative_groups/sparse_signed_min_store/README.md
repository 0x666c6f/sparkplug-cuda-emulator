# Sparse asynchronous signed minimum store

Spark A GB10 job 828 captured the CUDA 13.5 public `reduce_store_async`
overload taking `const cuda::atomic_ref<int, cuda::thread_scope_device>&`
with `cooperative_groups::less<int>`. Four sparse groups cover mixed
signs, a minimum tie, INT_MIN, a singleton and a negative-only pair.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, build this
directory and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The normal destinations
are -7, INT_MIN, -23 and -2. The unsigned-order control changes only
the first two destinations to 0 and INT_MAX. All 12 sentinel words
match the normal capture.

SHA-256 for the normal capture is
`a0d13877d003c0b2e539b85e2237d6056cd78d186603f64d13307c059f29d475`
and for the control it is
`b99cecc02a769febbf5eaecdb9d79b6f0e66dcb2c618d419323fb66a55d089cd`.
