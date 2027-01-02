# Sparse asynchronous unsigned pointer OR

Spark A GB10 job 924 captured the CUDA 13.5 public `reduce_store_async`
overload taking `unsigned*` with `cooperative_groups::bit_or<unsigned>`.
Sparse groups combine repeated high bits and overlapping low bits.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The OR destinations are
0x80000117, 0x4000f003, 0x80000000 and 0x00010003. Substituting XOR
changes exactly three destinations, to 0x107, 0xf000 and 3. The singleton
and all 12 sentinel words match.

SHA-256 for the normal capture is
`f586a523b0bd63ad7705f0695c4a06388acec8a6d1c317ed91957de155264952`
and for the control it is
`d1bba2631c22e3155d0f0d6fba588c5146886accde30b565cd6e731ec64ca746`.
