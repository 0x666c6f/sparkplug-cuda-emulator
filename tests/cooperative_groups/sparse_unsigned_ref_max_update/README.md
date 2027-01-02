# Sparse asynchronous unsigned atomic_ref maximum update

Spark A GB10 job 1074 captured the CUDA 13.5 coalesced-group
`reduce_update_async` overload using a device-scope unsigned
`cuda::atomic_ref` and `cooperative_groups::greater<unsigned>`.
Nonzero seeds and operands on both sides of bit 31 exercise comparisons
during the group reduction and the atomic update.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The emulator build calls the same `reduce_update_async` from
`<cooperative_groups/reduce.h>` with libcu++'s `<cuda/atomic>` as the CUDA build,
so set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory, such as
`include/cccl` of a CUDA toolkit.
It replays both 64-byte captures across ascending, descending and seeded:17.

The unsigned maximum destinations are 0xf0012345, 0xf0000000,
0x90000007 and 0x80000001. Signed ordering yields 0x7fffffff, 50,
0x90000007 and 0x7fffffff. Exactly three destinations change. The
singleton and all 12 guard words remain intact.

SHA-256 digests:

- `gb10.bin` → `1d2304ec6bafd332786a165ff1ba5a06aa213341afaf0b4956e4fa03c901719e`
- `gb10-control.bin` → `2fb31a64a28cb5ce5b0cb89aabc24ddf546b0679f522e85a750b4a07969820c1`
