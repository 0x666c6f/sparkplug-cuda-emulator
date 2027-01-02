# Sparse asynchronous signed pointer AND

Spark A GB10 job 973 captured the CUDA 13.5 coalesced-group
`reduce_store_async` overload with `int*` and
`cooperative_groups::bit_and<int>`. The vectors cover overlapping sign
and low bits, an all-ones operand, a zero operand and a negative singleton.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both
64-byte captures across ascending, descending and seeded:17.

The signed destinations are -2147483644, 0, -37 and 112. Substituting
`bit_or<int>` yields -1, -204, -37 and -1. Exactly three destinations
change. The singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `d489aae8b5c76279a034013c87c09628df7acdb0f8ab69e2b36a64ce4fab7bcb`
- `gb10-control.bin` → `8be42618b80cde39fc1f098efdb0b9678019f3c880b9651228da1bdde24a9d3d`
