# Sparse asynchronous unsigned atomic_ref minimum update

Spark A GB10 job 1081 captured the CUDA 13.5 coalesced-group
`reduce_update_async` overload using a device-scope unsigned
`cuda::atomic_ref` and `cooperative_groups::less<unsigned>`.
Nonzero seeds and operands on both sides of bit 31 exercise comparisons
during the group reduction and the atomic update.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_update_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit.
It replays both 64-byte captures across ascending, descending and seeded:17.

The unsigned minimum destinations are 41, 0x7ffffff0, 0x80000006 and 17.
Signed ordering yields 0x80000001, 0xf0000000, 0x80000006 and 0x80000000.
Exactly three destinations change. The singleton and all 12 guard words
remain intact.

SHA-256 digests:

- `gb10.bin` → `9ef4f0efd88b7eab2006c2655735911688a7578ef5a70025b03e2cc7748b109c`
- `gb10-control.bin` → `1f1b3a9bde0f023663fff83769fa7d53773e0334d44359b592003fbfbdefe845`
