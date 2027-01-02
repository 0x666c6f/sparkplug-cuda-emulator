# ld, st, atom and red of .shared::cluster from inline PTX

The translator lowers 120 forms of distributed shared memory (PTX ISA 9.5 Sections 9.7.9.8, 9.7.13.3 and 9.7.13.5)
onto the engine of `emu/ptx_dsmem.h`:

- plain `ld` and `st` of the 15 types as scalars, `.v2` and `.v4` of at most 16 bytes (78);
- the integer `atom` and `red` forms: `add`, `min`, `max`, `inc`, `dec`, `and`, `or`, `xor`, `exch`, `cas` (42).

An address is `[r]`, `[l]`, `[r+imm]` or `[l+imm]`, as from `mapa.shared::cluster` or `__cvta_generic_to_shared`.
Still refused by name: `.v8` of 8- and 16-bit types, `.weak`, `.volatile`, the ordered and scoped forms, and floating-point and
128-bit `atom`/`red`. These are the next families on the same engine.

`run.cu` includes the generated `forms.inc` and runs every form in each thread of 2 clusters of 4 blocks of 32 threads.
Every thread has slots of its own, so every value is fixed. The same source is built with nvcc for a GB10 and
translated for the emulator. `oracle.py` derives every byte from the PTX rules alone. Shift 1 sends every form to the
next rank: it is each form's negative control, and its bytes change in every form.

- `inline_ptx_cluster_shared` checks:
  - the translator's table against `forms.py`;
  - 15 spellings and 5 operand shapes that must be refused;
  - both shifts against the GB10 and the model;
  - two translator faults, zero extension and a dropped displacement, which must be detected;
  - two stops by name: a misaligned `.v4` access (a GB10 stops with 716) and an address in no block's window (700).
- `inline_ptx_cluster_shared_installed` builds the same source from a relocated install and checks both shifts.

GB10 (NVIDIA GB10, sm_121a, CUDA 13.5): gpuq gate 3096, each shift and each stop twice with identical bytes. The digests and source
hashes are in `gb10.json`. An address register of 64 bits with bits above 32 set is read by a GB10 through its low
32 bits (gpuq 3086). The engine stops there instead, so no form here uses such an address.
