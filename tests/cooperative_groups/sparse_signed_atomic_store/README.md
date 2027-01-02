# Sparse asynchronous signed sum store

Spark A GB10 job 867 captured the CUDA 13.5 public `reduce_store_async`
overload taking `cuda::atomic<int, cuda::thread_scope_device>&` with
`cooperative_groups::plus<int>`. Four sparse groups store into separate
destinations seeded with 7, 8, 9 and 10.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_update_async` and `reduce_store_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 64-byte
captures in ascending, descending and seeded:17 orders. The normal
destinations are -3, -6, -31 and 13. Substituting `reduce_update_async`
changes exactly those four words to 4, 2, -22 and 23. All 12 sentinel
words match.

SHA-256 for the normal capture is
`e793a117ac2d0264d544f2051dd7a96b53531ba1279b5458465041bc11309675`
and for the control it is
`5f0548a700b6df19ff27610d5ba1fbc1e1bd550b5680a97787c2a39aa5b83ba0`.
