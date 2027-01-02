# Sparse asynchronous signed pointer OR

Spark A GB10 job 990 captured the CUDA 13.5 coalesced-group
`reduce_store_async` overload with `int*` and
`cooperative_groups::bit_or<int>`. The vectors cover mixed signs,
repeated bits across sparse lanes and a negative singleton.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both
64-byte captures across ascending, descending and seeded:17.

The signed destinations are -2147483389, -13, -57 and -1. Substituting
`bit_xor<int>` yields 2, -45, -57 and 3. Exactly three destinations
change. The singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `e49f4f190c5f82606408c17b659a49a27d284078a6993f6300a3f98df5cf2dd7`
- `gb10-control.bin` → `d0999f2f049e85384fb51461eaea28ef3830d7da0ac405772081a1c6dec18021`
