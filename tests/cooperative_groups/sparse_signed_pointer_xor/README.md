# Sparse asynchronous signed pointer XOR

Spark A GB10 job 959 captured the CUDA 13.5 coalesced-group
`reduce_store_async` overload with `int*` and
`cooperative_groups::bit_xor<int>`. The vectors cover mixed signs,
paired negative operands, INT_MIN and a negative singleton.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both
64-byte captures across ascending, descending and seeded:17.

The signed destinations are -2147483644, -2, -123 and 1. Substituting
`bit_or<int>` yields -1, -1, -123 and -9. Exactly three destinations
change. The singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `dff56839ddcd34458476300d4ff242d80258fcae5fc222e389af782a52d7a1d9`
- `gb10-control.bin` → `c810690efe1f6f99d7ef8bf588b1382ebeb66ebc4969742af263e7b05643d68b`
