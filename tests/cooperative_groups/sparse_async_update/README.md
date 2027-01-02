# Sparse asynchronous atomic reduction update

Spark A GB10 job 772 captured the CUDA 13.5 public `reduce_update_async`
overload taking `cuda::atomic<unsigned, cuda::thread_scope_device>&`.
Four sparse groups update two guarded destinations. Their group sums are
52, 33, 30 and 0, including singleton and wraparound cases.

Build this directory against an installed cuda-emulator prefix by setting
CMAKE_PREFIX_PATH, then run CTest. The emulator build calls the same `reduce_update_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 24-byte
captures in ascending, descending and seeded:17 orders. The normal
destinations are 92 and 20. The misdirected update changes exactly those
two words to 40 and 72. All four guard words must match in both runs.

SHA-256 for the normal capture is
`e289aeceb27373f477f4e33001f5820439fafb22acab7b79c3c9b839a6f07138`
and for the control it is
`e8e107bce3067891c6e0327df71041cfc809f1c2c319c178a4618c395b2dfe24`.
