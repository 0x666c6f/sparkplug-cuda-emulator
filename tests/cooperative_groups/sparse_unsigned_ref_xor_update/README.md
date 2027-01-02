# Sparse asynchronous unsigned atomic_ref XOR update

Spark A GB10 job 1038 captured the CUDA 13.5 coalesced-group
`reduce_update_async` overload using a device-scope unsigned
`cuda::atomic_ref` and `cooperative_groups::bit_xor<unsigned>`.
Nonzero destination seeds exercise the atomic combination with the
group reduction.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_update_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit.
It replays both 64-byte captures across ascending, descending and seeded:17.

The XOR destinations are 0, 0xa5000001, 0x90000005 and 0x80000000.
Substituting OR yields 0xc0000022, 0xffffffff, 0x90000005 and 0x80000011.
Exactly three destinations change. The singleton and all 12 guard words
remain intact.

SHA-256 digests:

- `gb10.bin` → `3344d92f6d3676966cc04fd90690a300c4afa8a7a8ae728bca3d5ffddb36769c`
- `gb10-control.bin` → `82e7845ebe9e89195abef3b22e04518175bafb3d35e2d671ac3a0b7545c3ecf0`
