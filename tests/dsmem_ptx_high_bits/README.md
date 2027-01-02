# The high bits of a 64-bit .shared::cluster address

`check.cpp` runs one case per process in a cluster of 2 blocks: thread 0 of block 0 reaches rank 1 through a
`mapa.shared::cluster.u32` address with `ld`, `st` and `atom` `.shared::cluster`. The cases:

- the address in a 64-bit register with no high bits (5), with bit 32 (3, 9), bit 40 (4, 10), bits 32 and 40 (11) and all
  32 high bits (12) set, for `ld.u32`, `st.u32` and `atom.add.u32`: a GB10 uses the low 32 bits alone, and so does
  `emu/ptx_dsmem.h`;
- misaligned `ld.v4.u32`, `ld.u32`, `ld.u64`, `atom.add.u32` and `st.u32` (0, 1, 2, 6, 7): the GB10 ends the launch with
  cudaErrorMisalignedAddress (716), and the emulator stops with the instruction's name and 716;
- an address in no window (8): the GB10 gives cudaErrorIllegalAddress (700), and the emulator stops with 700.

`gb10.txt` is what GB10 gpuq gate 3143 (built and run by `gb10-probe`) printed for the unchanged file, twice, with
the same lines. Its cases 0 to 8 are the same bytes as an earlier run by another probe, gpuq 3086 (`gpuq3086.txt`).

Tests:
- `dsmem_ptx_high_bits`: each case prints the GB10's line, or stops where the GB10 gave 716 or 700.
- `dsmem_ptx_high_bits_control`: a model of rank 1's bytes that reads the low 32 bits gives the GB10's lines, and the
  emulator's. The same model honouring the high bits would change 6 of them. An engine that stops at a value past
  32 bits, as this one did before, fails this test and the first.
- `dsmem_ptx_high_bits_installed`: the first test, built against a relocated install.
