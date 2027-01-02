# Global cache operators under a guard, at a displacement and in float registers

An audit of the inline-PTX translator found three compositions of the 564 global cache-operator spellings that ptxas
13.5 takes for sm_121a but the translator refused by name:

- a guard predicate (`@p`, `@!p`);
- a `[reg+imm]` address;
- a 32- or 64-bit bit or integer element in a `.f32` or `.f64` register.

All three are now taken (`GLOBAL_COP` in `tools/inline_ptx.py`). The forms that stay refused by name are listed in
[docs/PTX_COP_COMPOSITIONS.md](../../docs/PTX_COP_COMPOSITIONS.md).

`generate.py` writes `comp.cu`. One thread runs each spelling in five slots of its record:

| Slot | What runs | Expected result |
| --- | --- | --- |
| 0 | A true guard, at a displacement that varies up to ±2^31 | The access runs |
| 1 | A false guard at a valid address | A load keeps its sentinel registers; a store leaves the slot |
| 2 | `@!p` with p false | The access runs |
| 3 | A false guard at an address in no space | Nothing happens; a GB10 stops the run if it does |
| 4 | The 252 spellings with a 32- or 64-bit bit or integer element, in a float register | The register holds the element's bits |

The input in slot 4 holds NaN payloads, infinities, signed zeros and subnormals. `oracle.py` models the bytes from
the PTX ISA, independently of the translator.

- `inline_ptx_cop_compositions` checks:
  - that the translator's `GLOBAL_COP` equals `forms.py`;
  - that 3,916 other forms stay refused by name: other register kinds, displacements past signed 32 bits, sums, a minus
    sign, and guarded loads into outputs with no value before the guard;
  - the bytes against the GB10 and the model;
  - the mutant: one load moved by one element and one store's guard turned around, so that those two records alone
    change;
  - four faults, each detected: the displacement dropped, the guard ignored, the guard inverted, and the float bits
    passed through an add.
- `inline_ptx_cop_compositions_installed` builds the same source from a relocated install and checks the bytes.

GB10 (NVIDIA GB10, sm_121a, CUDA 13.5): gpuq gate 3875, normal and mutant twice each, all equal. The `live` run, slot
3's load with a true guard, stops with `cudaErrorIllegalAddress`. Digests are in `gb10.json`.
