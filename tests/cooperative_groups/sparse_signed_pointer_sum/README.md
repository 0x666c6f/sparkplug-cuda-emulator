# Sparse asynchronous signed pointer sum cancellation

Spark A GB10 job 1028 captured the CUDA 13.5 coalesced-group
`reduce_store_async` overload with `int*` and
`cooperative_groups::plus<int>`. Job 881 used mixed signs with nonzero
results. These vectors add exact cancellation to zero, including operands
near INT_MAX. Positive and negative subtotals each fit in a signed int,
so any partial sum fits.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both
64-byte captures across ascending, descending and seeded:17.

The signed sums are 0, -2, -23 and 0. Substituting maximum yields
2147483630, 428, -23 and 73. Exactly three destinations change. The
singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `cc20732a6472357e7024bf2e46f3e3a758b08f056bb311c50b665d9d2ca3e283`
- `gb10-control.bin` → `2cb901ec5601a1207104681d8e70c99af51b088fbd1892f4a858dceb7960f005`
