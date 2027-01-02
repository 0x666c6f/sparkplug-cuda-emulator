# Explicit .weak loads and stores outside global and parameter memory

`ld.weak` and `st.weak` in generic, `.shared`, `.shared::cta`, `.local` and (loads only) `.const` memory, against a GB10.

- PTX ISA 9.5 (ld, st): when no order is spelled, `.weak` is assumed. ptxas 13.5 gives the same SASS for both
  spellings on sm_121a; the whole `weak.cu` and `plain.cu` builds have identical SASS.
- `forms.py`: 510 candidates, of which ptxas 13.5 takes 391 (frozen digest; the rule is exact over all of them). In
  scope are 351: every accepted spelling except `v8` of an 8- or 16-bit type (outside the ISA grammar, no plain
  lowering) and generic 256-bit accesses (see below). Candidates leave out `v8` loads of 8- and 16-bit types: ptxas
  13.5 crashes on some of them, and on `ld.weak.const.v8.{b8,u8,s8}` it crashes in one run and accepts in another.
- `generate.py` writes `weak.cu` (one block per spelling, one thread), `plain.cu` (the same without `.weak`) and
  `mutant.cu` (one scalar `s8` load read as `u8`). Generic accesses go to global, shared and local memory in turn.
- `oracle.py` is the independent model of the records.
- `check.py`: the rule, the translator over every candidate (it takes exactly the 351 and their plain twins), 14
  spellings refused by name, then the emulator's bytes equal to the model, to the GB10 (`gb10.json`, gpuq gate 2836,
  each build twice), and to the plain build; the mutant changes its record only; a translator that reads a `.weak`
  signed load as unsigned is caught.

Still refused, with the spelling named:
- `.shared::cluster` (no plain lowering).
- `st.weak.const`, and every spelling ptxas refuses.
- Generic 256-bit accesses (`v4` of a 64-bit type, `v8` of a 32-bit type). On a GB10 these stop with
  cudaErrorInvalidAddressSpace when the address is in shared or local memory (gpuq 2832; the same accesses to global
  memory run), while the plain generic lowering does not stop there. The plain `ld.v8.b32` and the like keep their
  existing lowering.
