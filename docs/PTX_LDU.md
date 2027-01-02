# ldu

`ldu{.global}{.v2,.v4}.T` loads read-only data from an address that is the same in every lane that runs it (PTX ISA
9.5 Section 9.7.10.10). ptxas 13.5 takes 78 spellings for sm_121a, and all 78 are lowered:

- `ldu` and `ldu.global`;
- `.b8` to `.b128`, `.u8` to `.u64`, `.s8` to `.s64`, `.f32` and `.f64`, as scalars;
- `.v2` of all of them except `.b128`, and `.v4` of the 8-, 16- and 32-bit ones.

ptxas refuses `.v4` of 64-bit types, vectors of `.b128` and every `.v8`, and the translator refuses them too.

A GB10 runs `ldu` as a plain weak load: `LDG.E`, or `LD.E` for the generic form. The emulator gives the same bytes
through `emu::uniform_load` and also checks the definition. Each asm statement is one site, and the lanes that meet
there are those of `__activemask()`. The emulator stops when:
- one of those lanes has another address;
- the memory is not read-only (not in a `emu::weights` region);
- the address is not a multiple of the size. A GB10 stops here too, with 716.

A GB10 still loads in the first two cases, because the ISA leaves them undefined. Tests: `tests/ptx_ldu` (GB10 gpuq
gate 3153) and `tests/ldu_uniform` (the convergence rule, GB10 gpuq gate 2656).
