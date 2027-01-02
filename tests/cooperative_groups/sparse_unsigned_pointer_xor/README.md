# Sparse asynchronous unsigned pointer XOR

GB10 job 924 exercised unsigned pointer XOR as the OR fixture's fault
control. This standalone fixture covers XOR as the expected operation
with distinct vectors for paired-bit cancellation, a zero result and a
singleton. It calls CUDA 13.5 `reduce_store_async` with `unsigned*`
and `cooperative_groups::bit_xor<unsigned>`.

The XOR destinations are 4, 0, 0x12345678 and 1. Substituting
`bit_or<unsigned>` produces 0x81000015, 0xffffffff, 0x12345678 and
0x80000021. Exactly three destination words change. The singleton and
all 12 sentinel words match.

Set CMAKE_PREFIX_PATH to a relocated cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It verifies ascending,
descending and seeded:17 schedules against both 64-byte GB10 captures from job 947.

Compile and link the CUDA fixture with
`nvcc -std=c++17 -O3 -arch=sm_121a fixture.cu -o capture`.
GB10 job 947 captured both variants. SHA-256 digests:


- `gb10.bin` — `62aca80cffe4320583f9af31d72da0015974614c617c60e903234c5e5f4eefa4`
- `gb10-control.bin` — `811dd3ada824bcf17be94b6246aa06490b55390d282814b2f658023badd3ae39`
