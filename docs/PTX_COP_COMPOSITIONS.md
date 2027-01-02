# Global cache operators under a guard, at a displacement and in float registers

The 564 global cache-operator spellings of [cache-operator types](PTX_CACHE_TYPES.md) (`ld.global.{ca,cg,cs,lu,cv}`,
`ld.global.{ca,cg,cs}.nc` and `st.global.{wb,cg,cs,wt}`, 47 types each) are taken in three compositions that real
kernels write and that ptxas 13.5 accepts for sm_121a:

| Composition | Example | Lowering |
| --- | --- | --- |
| A guard predicate | `@p ld.global.cg.u32 %0, [%1];`, `@!p st.global.wt.v4.f32 [%0], {...};` | The access runs only when the guard holds. A load that does not run leaves its registers. A store that does not run writes nothing. No address is checked. |
| A `[reg+imm]` address | `ld.global.cg.u32 %0, [%1+-8];` | The address is the register plus the signed 32-bit literal, in decimal or hex. |
| Bits in a float register | `ld.global.cg.b32 %0, [%1];` with `"=f"`, `st.global.cs.v2.u64 [%0], {%1, %2};` with `"d"` | A 32- or 64-bit bit or integer element goes into or comes from a `.f32` or `.f64` register of its size, bit for bit, with NaN payloads and signed zeros unchanged. |

These still stop by name:

- A guarded load into an `=` output with no value before the guard. On the false path that output would hold nothing. An `=` output set by an earlier instruction, such as `mov.b32 %0, 0; @p ld.global.cg.u32 %0, [%1];`, is taken.
- Float registers wider than the element, such as a `.b32` element in a `.f64` register or an 8-bit element in a `.f32` register. ptxas 13.5 takes these, but no capture here defines what the register holds.
- Register kinds that ptxas refuses, such as a `.b64` element in a `.f32` register.
- Displacements past signed 32 bits, sums such as `[%1+4096+8]`, and `[%1-8]`, which ptxas refuses.

Test: `tests/ptx_cop_compositions`, GB10 gpuq gate 3875.

- Each spelling runs in five compositions, with independently varied controls:
  - under a true guard, at a displacement that varies up to ±2^31;
  - under a false guard at a valid address;
  - under `@!p`;
  - under a false guard at an address in no space, which a GB10 stops when the guard is true;
  - for the 252 spellings with a 32- or 64-bit bit or integer element, in a float register.
- A mutant moves one load by one element and turns one store's guard around. Exactly those two records change, on the GB10 as on the emulator.
- Four faults are each detected: the displacement dropped, the guard ignored, the guard inverted, and float bits passed through an add.
