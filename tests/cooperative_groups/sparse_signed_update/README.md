# Sparse asynchronous signed sum update

Spark A GB10 job 857 captured the CUDA 13.5 public `reduce_update_async`
overload taking `const cuda::atomic_ref<int, cuda::thread_scope_device>&`
with `cooperative_groups::plus<int>`. Four sparse groups update separate
destinations seeded with 11, 12, 13 and 14.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_update_async` and `reduce_store_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays
both 64-byte captures in ascending, descending and seeded:17 orders.
The normal destinations are 10, 16, -10 and 11. Substituting
`reduce_store_async` replaces exactly those four words with the group
sums -1, 4, -23 and -3. All 12 sentinel words match.

SHA-256 for the normal capture is
`4a9b5f0b4b46e004c99585e6e3656637eafb8be1e067e158e5aa79584c11a354`
and for the control it is
`8018d143cff07170289cfa65b6fd32f239fe47f6fd25428055838004f43c175e`.
