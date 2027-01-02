# Sparse asynchronous reduction store

Spark A GB10 job 748 captured the CUDA 13.5 public unsigned-pointer
`reduce_store_async` overload on sparse coalesced groups. The synchronized
destinations are 52, 33, 30 and 0, including singleton and wraparound cases.

Build this directory against an installed cuda-emulator prefix by setting
CMAKE_PREFIX_PATH, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It checks final
values after synchronization in ascending, descending and seeded:17
orders. The two retained 64-byte captures cover the normal result and
the deliberate wrong-destination control. In the control, block 0's
destination stays at 7 and its neighbor receives 52. All other words
match the normal result.

SHA-256 for the normal capture is
`a560b8185ac8f687eb8e7e6981470c9625aaa7ee3e24e23f96f5cc574a35d49e`
and for the control it is
`680b3e4f2515b1d726e0d6f1a48576e9de1b93fffc3ce7956fe252babc9599b3`.
