# Sparse asynchronous unsigned atomic_ref OR update

Spark A GB10 job 1049 captured the CUDA 13.5 coalesced-group
`reduce_update_async` overload using a device-scope unsigned
`cuda::atomic_ref` and `cooperative_groups::bit_or<unsigned>`.
High-bit operands and nonzero seeds exercise the atomic combination
with the group reduction.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_update_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit.
It replays both 64-byte captures across ascending, descending and seeded:17.

The OR destinations are 0x80000165, 0xc0000012, 0x8000000c and 0x8000000a.
Substituting XOR yields 0x80000065, 0x10, 0x8000000c and 0x80000002.
Exactly three destinations change. The singleton and all 12 guard words
remain intact.

SHA-256 digests:

- `gb10.bin` → `e8f6970c78266a13c797bf423457c4c649d0c60fb00d3a7a87d28203b0b9bb44`
- `gb10-control.bin` → `fae96e7611a50ee244f1be459d9c1f337e235b1f0cd2574d2f0ba5398c1d1e87`
