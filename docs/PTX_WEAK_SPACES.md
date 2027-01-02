# Explicit `.weak` on loads and stores outside global memory

`.weak` is the order that `ld` and `st` take when none is spelled (PTX ISA 9.5). tools/inline_ptx.py lowers an
explicit `ld.weak` or `st.weak` in generic, shared, shared::cta, local or constant memory as the plain access of the
same spelling without `.weak`, where that access is lowered. `.global` goes through the hinted forms
(docs/PTX_GLOBAL_HINTS.md) and `.param` through the entry-parameter loads.

| | Spellings |
|---|---|
| candidates (`ld.weak` in 5 spaces, `st.weak` in 4) | 510 |
| taken by ptxas 13.5 for sm_121a | 391 |
| lowered, equal to the GB10 byte for byte (tests/ptx_weak_spaces, gpuq gate 2836) | 351 |

Refused by name: `.shared::cluster`, `st.weak.const`, `v8` of an 8- or 16-bit type (outside the ISA grammar), and
generic 256-bit accesses. A GB10 stops a generic 256-bit load or store with cudaErrorInvalidAddressSpace when its
address is in shared or local memory (gpuq 2832), and the plain generic lowering does not stop there yet.

No memory-ordering claim is made beyond the plain access: a weak access has no order, and the emulator runs one lane
at a time.
