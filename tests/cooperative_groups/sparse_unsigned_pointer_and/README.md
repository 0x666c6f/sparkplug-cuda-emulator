# Sparse asynchronous unsigned pointer AND

Spark A GB10 job 937 captured the CUDA 13.5 public `reduce_store_async`
overload taking `unsigned*` with `cooperative_groups::bit_and<unsigned>`.
Sparse groups combine common high and low bits, an all-ones operand,
a zero operand and a singleton.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The AND destinations are
0x80000003, 0, 0xffffffff and 1. Substituting OR changes exactly three
destinations, to 0xffffffff, 0xf1f0 and 0x30001. The singleton and all 12
sentinel words match.

SHA-256 for the normal capture is
`6707bae0fd8136689f3534cfd8050862cd8d1bfea1a0b134a973f35a27d9e23b`
and for the control it is
`f1ef89f981b0e428cdc1942435339af47a9ef328b4c51f517867a5e854a7ce3c`.
