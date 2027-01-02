# ldu from inline PTX

The translator lowers all 78 `ldu` spellings that ptxas 13.5 takes for sm_121a (PTX ISA 9.5 Section 9.7.10.10):
`ldu` and `ldu.global`, 15 types as scalars, `.v2` and `.v4` of at most 16 bytes. Each asm statement is a site of its
own for `emu::uniform_load` (emu/cuda_emu.h), which checks the definition of `ldu`:
- the lanes that meet at the statement must use one address;
- the memory must be read-only (a weight);
- the address must be a multiple of the size.

Then the bytes go to the registers as for `ld`: `.s` types are sign-extended, the others zero-extended, and `.f32`,
`.f64` and `.b128` are raw bits. The address is `[l]` or `[l+imm]`.

`run.cu` includes the generated `forms.inc` and runs every spelling in each thread of 2 warps. The address is the same
in all lanes of a warp and differs between the warps. `oracle.py` derives every byte from the PTX rules alone. Shift 1
moves the address of every form: it is each form's negative control, and its bytes change in every form.

- `inline_ptx_ldu` checks:
  - the translator's table against `forms.py`;
  - 6 spellings that ptxas refuses and 4 operand shapes;
  - both shifts against the GB10 and the model;
  - two translator faults, zero extension and a dropped displacement, which must be detected;
  - three stops: lanes with different addresses, a misaligned address, and memory the kernel wrote.
- `inline_ptx_ldu_installed` builds the same source from a relocated install and checks both shifts.

**GB10** (NVIDIA GB10, sm_121a, CUDA 13.5): gpuq gate 3153, each shift and each case twice, with identical bytes.
Digests and source hashes are in `gb10.json`. ptxas compiles `ldu` to a plain `LDG.E` (`LD.E` for generic), so a GB10
still loads in the divergent and written cases, which lie outside the definition. It stops a misaligned `ldu` with 716.
