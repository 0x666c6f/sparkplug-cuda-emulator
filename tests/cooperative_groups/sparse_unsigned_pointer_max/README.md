# Sparse asynchronous unsigned pointer maximum

Spark A GB10 job 910 captured the CUDA 13.5 public `reduce_store_async`
overload taking `unsigned*` with `cooperative_groups::greater<unsigned>`.
Each sparse group writes its unsigned maximum to a guarded destination.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The normal destinations are
0x80000010, 0xffffffff, 0x80000000 and 17. Signed ordering changes only
the first two destinations to 0x7ffffffe and 3. All 12 sentinel words match.

SHA-256 for the normal capture is
`de98b4d671a9f61aca6660e486e4baeddfb3b6a32f85ae58ce88775759fe27fe`
and for the control it is
`ea4b6923408c3e694fda8a61fd39a33f1e9268dc75982a01af00171ebc795d64`.
