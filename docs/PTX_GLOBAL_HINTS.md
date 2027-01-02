# Eviction priorities, cache policies and prefetch sizes on global loads and stores

`ld.global` and `st.global` take qualifiers that tell a GB10 where to keep a line:
- `.L1::evict_normal`, `.L1::evict_unchanged`, `.L1::evict_first`, `.L1::evict_last`, `.L1::no_allocate`;
- `.L2::evict_normal`, `.L2::evict_first`, `.L2::evict_last`;
- `.L2::cache_hint` with a policy operand;
- on loads, a prefetch size `.L2::64B`, `.L2::128B` or `.L2::256B`.

They do not change the bytes. A spelling that ptxas 13.5 takes for `sm_121a` is lowered as the same access without
them. The policy operand is checked as for every cache hint ([cache policies](PTX_CREATEPOLICY.md)). `.weak` is the
default order. The emulator has no model of the caches.

## Which spellings ptxas takes

[tests/ptx_global_hints/forms.py](../tests/ptx_global_hints/forms.py) holds the 181,632 candidates: `ld` and `st`;
plain, `.weak`, `.volatile`, and `.relaxed`/`.acquire` (loads) or `.relaxed`/`.release` (stores) at four scopes; every
combination of the qualifiers above; 43 types (scalars, `v2`, `v4`, `b128`). ptxas 13.5 takes 33,275 of them, by
three rules that equal its answers on all 181,632:
- a store takes no prefetch size;
- `.volatile` takes no `.L1::` qualifier and no cache hint;
- `.L2::evict_*` goes only with `v4` of a 64-bit type.

## Scope

The translator takes the 10,835 accepted spellings whose access without the qualifiers it already lowers. That is
plain, `.weak` and `.volatile` in all 43 types, and `.relaxed`, `.acquire` and `.release` at `cta`, `gpu` and `sys` in
11 scalar types. Before this, main took 307 of the 33,275.

The other 22,440 accepted spellings stop by name, as their hint-free forms do. Those are ordered accesses at
`cluster` scope, or with 8-bit, vector or `b128` types. Spellings that ptxas refuses also stop by name. Spellings
that had a lowering of their own keep it.

## Evidence

- **GB10 (gpuq gate 2304, CUDA 13.5):** the generated `hints.cu` runs every in-scope spelling once, against fixed
  bytes. 8- and 16-bit values sit in 16-, 32- and 64-bit registers, and FP values in FP and integer registers, so
  sign and zero extension and truncation show. Its 346,720 bytes, and those of a mutant reading one `.s8` as `.u8`,
  were equal in two runs each.
- **`inline_ptx_global_hints` requires:**
  - the rule's accepted list to have ptxas's digest, and the translator to take exactly in-scope or accepted spellings;
  - the emulator's bytes to equal the GB10's and the independent model (`oracle.py`);
  - the mutant to change its one record;
  - eight spellings to stop by name;
  - a translator that reads signed elements as unsigned to be caught.

## With a cache operator or `.nc`

The same qualifiers on `ld.global.{ca,cg,cs,lu,cv}`, `ld.global.nc`, `ld.global.{ca,cg,cs}.nc` and
`st.global.{wb,cg,cs,wt}` are lowered the same way: as the access with its cache operator and `.nc` but without the
hints, where main lowers that access.

[tests/ptx_cop_hints/forms.py](../tests/ptx_cop_hints/forms.py) holds 153,408 candidates. They cover:
- loads with no cache operator or one of the five, each with and without `.nc`;
- stores with no cache operator or one of the four;
- every combination of the qualifiers above;
- 47 types (those above plus `v8` of the 32-bit types).

ptxas 13.5 takes 12,780 of them. These rules equal its answers on all 153,408:
- a store takes no prefetch size;
- a cache operator takes no `.L1::` qualifier;
- `.lu` and `.cv` take no `.nc`;
- `v8` exists only for 32-bit types;
- `.L2::evict_*` goes only with `v4` of a 64-bit type or `v8` of a 32-bit type.

`v8` of a 16-bit type crashes ptxas 13.5 (segmentation fault) and is not a candidate.

**Scope.** The translator now also takes 3,014 hinted spellings: a cache operator or `.nc`, at least one hint, and an
access without hints that main lowers. Of these:
- 2,922 were new;
- 92 are `.nc` forms of `<cuda/ptx>` that already had a lowering of their own, and they keep it.

Main lowers each cache operator in 29 types and `.nc` in 37. Hinted spellings of the other types stop by name, as
their hint-free forms do. So do all `ld.global.{ca,cg,cs}.nc` forms and every `v8` form. In all, the translator takes
6,613 of the 12,780, and nothing that ptxas refuses.

**Evidence.**
- **GB10 (gpuq gate 2568, CUDA 13.5):** the generated `hints.cu` runs each of the 3,014 once, against fixed bytes, with
  the input bound read-only as `.nc` requires. Its 96,448 bytes were equal in two runs, and so were those of a mutant
  that reads one `.nc` `.s8` as `.u8`. The hints reach the machine code, for example
  `LDG.E.NA.LTC256B.64.CONSTANT` and `LDG.E.EU.LTC128B.128.CONSTANT`.
- **`inline_ptx_cop_hints` requires:**
  - the rule's accepted list to have ptxas's digest;
  - every in-scope spelling to be taken, and nothing that ptxas refuses;
  - the emulator's bytes to equal the GB10's and the independent model;
  - the mutant to change its one record;
  - nine spellings to stop by name;
  - a translator that reads signed elements as unsigned to be caught (175 records).
