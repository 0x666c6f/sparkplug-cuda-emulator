# .u32 loads of the LOADS table in 64-bit registers

`tests/ptx_wide_registers` found 100 plain, `.weak` and `.volatile` spellings whose 32-bit elements the translator
refused in a 64-bit register, while the `.b32` and `.s32` spellings of the same forms were taken. All 100 reach the
`LOADS` entries of `tools/inline_ptx.py`: `ld.global.u32` (directly or as the base of a hinted or `.weak` spelling),
`ld.global.L2::cache_hint.b32` and the `L1::no_allocate` `v4.u32` forms. Those entries took only a 32-bit register.
A 64-bit register now gets the element zero-extended (`emu::ptx::zero_extend`), as PTX defines for an unsigned type.
The `.v8` forms stay refused by name, because ptxas 13.5 stops with an internal compiler error (C7907) on a `.v8`
load of 32-bit elements into 64-bit registers.

The statements, input, harness (`run.cu`, `common.h`) and model (`oracle.py`) are those of
`tests/ptx_wide_registers`. The input's words alternate in sign, and a scalar load runs from a positive and a
negative word. That test leaves these 100 to this one (`spellings.txt`), so its own GB10 source is unchanged.

- `inline_ptx_loads_wide_registers` checks:
  - all 100 taken in 64-bit registers, and the `.v8` ones refused by name;
  - the bytes against the GB10 and the model;
  - an address mutant, in which the first scalar spelling reads the next (negative) word: only its record changes, on
    the GB10 as on the emulator;
  - two header faults in `zero_extend`, one that leaves the upper half set and one that sign-extends, each detected.
- `inline_ptx_loads_wide_registers_installed` builds the same source from a relocated install and checks the bytes.

GB10 (NVIDIA GB10, sm_121a, CUDA 13.5): gpuq gate 3350, normal and mutant twice each, all equal. Digests are in
`gb10.json`.
