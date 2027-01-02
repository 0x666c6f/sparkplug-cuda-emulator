# Sparse asynchronous signed pointer minimum

Spark A GB10 job 1002 captured the CUDA 13.5 coalesced-group
`reduce_store_async` overload with `int*` and
`cooperative_groups::less<int>`. The vectors cover mixed signs,
INT_MIN, zero and a negative singleton.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both
64-byte captures across ascending, descending and seeded:17.

The signed destinations are -2147483648, -7, -19 and -1. Comparing the
same operands as unsigned yields 6, 0, -19 and 24. Exactly three
destinations change. The singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `9f8404aaf5adfce1a1d1db6eb4238eafc890e9996b34544ccf576a8aafae634b`
- `gb10-control.bin` → `5acb813225ee6733e20c2f43fddda49a9aced3e3eb083ba449a0ce3ddd246fd4`
