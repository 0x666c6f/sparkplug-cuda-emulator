# ld, st, atom and red of .shared::cluster

These instructions read and write the shared memory of any block of the cluster (distributed shared memory) through a
`.shared::cluster` address. `mapa.shared::cluster` gives that address for another rank, and `__cvta_generic_to_shared`
gives it for the block's own memory. The translator lowers them onto `emu/ptx_dsmem.h`, the engine of Emu Clusters.

| Forms | Count | On the emulator |
|---|---|---|
| `ld`, `st` of `.b8`-`.b128`, `.u8`-`.u64`, `.s8`-`.s64`, `.f32`, `.f64`; scalar, `.v2`, `.v4` up to 16 bytes | 78 | Sign extension for `.s` into a wider register, zero extension otherwise; a store keeps the low bytes; `.b128` is two 64-bit lanes, low half first |
| `atom`, `red` `.add` (u32, s32, u64), `.min`/`.max` (u32, s32, u64, s64), `.inc`/`.dec` (u32), `.and`/`.or`/`.xor` (b32, b64); `atom` `.exch`, `.cas` (b32, b64) | 42 | Relaxed host atomics, the old value for `atom` |

Addresses are `[r]`, `[l]`, `[r+imm]` and `[l+imm]`. The sum is taken in the width of the register.

**GB10 behaviour (sm_121a, CUDA 13.5):**
- All 120 forms match byte for byte over 2 clusters of 4 blocks (`tests/ptx_cluster_shared`, gpuq gate 3096).
- A misaligned access stops a GB10 with `cudaErrorMisalignedAddress` (716). So does a `ld`, `st` or `atom` at an
  address in no block's window, with `cudaErrorIllegalAddress` (700). The emulator stops in both cases with the
  instruction's name.
- A 64-bit address register with bits above 32 set is read through its low 32 bits on a GB10 (gpuq 3086). The engine
  stops there.
- ptxas narrows a vector load whose other lanes are unused. A misaligned `.v4` load that keeps only its first lane
  becomes an aligned 4-byte load and does not stop.

**Still refused, with the spelling named:**
- `.v8` of 8- and 16-bit types, which ptxas 13.5 accepts outside the PTX ISA 9.5 grammar;
- `.weak`;
- `.volatile`;
- the ordered and scoped forms (`.relaxed`, `.acquire`, `.release`, and `.cta`/`.cluster`/`.gpu`/`.sys` without an order);
- floating-point and 128-bit `atom` and `red`.
