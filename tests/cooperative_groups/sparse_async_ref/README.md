# Sparse asynchronous atomic-reference reduction update

Spark A GB10 job 786 captured the CUDA 13.5 public `reduce_update_async`
overload taking `const cuda::atomic_ref<unsigned, cuda::thread_scope_device>&`.
Four sparse groups update two aligned, guarded words. The group sums
are 41, 37, 30 and 0, and the seeds are 11 and 2³² − 4.

Build this directory against an installed cuda-emulator prefix by setting
CMAKE_PREFIX_PATH, then run CTest. The emulator build calls the same `reduce_update_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 24-byte
captures in ascending, descending and seeded:17 orders. The normal
destinations are 89 and 26. The misdirected update changes exactly those
two words to 48 and 67. All four guard words must match in both runs.

SHA-256 for the normal capture is
`a7108ef6e624d9ef92c9a0517ad1ab0a779f7c75b70c0c1c49fcf0dfa107ce21`
and for the control it is
`be48a00b2d087467a1096df1dafd276fae2e362c2accf3084d2c467bce4250d1`.
