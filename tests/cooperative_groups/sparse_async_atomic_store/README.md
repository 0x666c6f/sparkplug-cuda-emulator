# Sparse asynchronous atomic reduction store

Spark A GB10 job 802 captured the CUDA 13.5 public `reduce_store_async`
overload taking `cuda::atomic<unsigned, cuda::thread_scope_device>&`.
Four sparse groups store unsigned XOR results of 42, 29, 30 and
0xfffffffe, respectively.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, build this
directory and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The misdirected store leaves
the first destination at its seed of 7 and writes 42 to its alternate.
All other destination and guard words must match the normal capture.

SHA-256 for the normal capture is
`d7968bcd8ef7d21e6777b58ea10c69a16ec6b00fafc0f7de6062b3b569620997`
and for the control it is
`8a50d2698a0025f856cabe662efb5623d03c456c3a02953122dd3c1007f592c2`.
