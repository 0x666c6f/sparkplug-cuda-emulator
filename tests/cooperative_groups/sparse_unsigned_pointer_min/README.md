# Sparse asynchronous unsigned pointer minimum

Spark A GB10 job 896 captured the CUDA 13.5 public `reduce_store_async`
overload taking `unsigned*` with `cooperative_groups::less<unsigned>`.
Each sparse group writes its unsigned minimum to a guarded destination.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The normal destinations are
0, 0x7fffffff, 0xffffffe9 and 0xfffffffe. Signed ordering changes only
the first two destinations to 0xfffffff9 and 0x80000000. All 12 sentinel
words match.

SHA-256 for the normal capture is
`b99cecc02a769febbf5eaecdb9d79b6f0e66dcb2c618d419323fb66a55d089cd`
and for the control it is
`a0d13877d003c0b2e539b85e2237d6056cd78d186603f64d13307c059f29d475`.
