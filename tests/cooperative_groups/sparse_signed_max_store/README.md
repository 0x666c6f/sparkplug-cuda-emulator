# Sparse asynchronous signed maximum store

Spark A GB10 job 844 captured the CUDA 13.5 public `reduce_store_async`
overload taking `const cuda::atomic_ref<int, cuda::thread_scope_device>&`
with `cooperative_groups::greater<int>`. Four sparse groups cover a
negative maximum tie, mixed signs with INT_MIN and INT_MAX, a singleton,
and a negative/zero pair.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 64-byte
captures in ascending, descending and seeded:17 orders. The normal
destinations are -3, INT_MAX, -23 and 0. The unsigned-order control
changes only the second and fourth destinations to -1 and -8. All 12
sentinel words match the normal capture.

SHA-256 for the normal capture is
`1aff6d6cafb1e507e052309c1ff39439784bd5213a8553f41b6017baf2c0936c`
and for the control it is
`dd5fcffcd6a2973fe6011f54b4ac25633e5bc41e4edc90f4581c8474018b93ee`.
