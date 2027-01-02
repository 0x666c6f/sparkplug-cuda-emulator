# Sparse asynchronous signed pointer maximum

Spark A GB10 job 1017 captured the CUDA 13.5 coalesced-group
`reduce_store_async` overload with `int*` and
`cooperative_groups::greater<int>`. The vectors cover mixed signs,
INT_MIN, INT_MAX, zero and a negative singleton.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both
64-byte captures across ascending, descending and seeded:17.

The signed destinations are 2147483647, 0, -29 and 19. Comparing the
same operands as unsigned yields -1, -8, -29 and -3. Exactly three
destinations change. The singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `6c7b692903f6f03c969283a905eec06b722a7b9c1e8714fdaaa59b2398803539`
- `gb10-control.bin` → `ca6161fefcc1cbd83cd89a0931d337cd4afdc55482cf082bd4b59ba2e253f425`
