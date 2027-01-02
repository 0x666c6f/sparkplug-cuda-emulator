# FP16, BF16 and f32-vector atom/red .add at every order and scope

`tools/inline_ptx.py` lowered 116 spellings of `atom`/`red` `.add` on `.noftz.f16`, `.noftz.bf16`, `.noftz.f16x2`, `.noftz.bf16x2`, `.v2.f32`
and `.v4.f32` (`FLOAT_ADDS`). ptxas 13.5 takes 800 for sm_121a outside shared::cluster; `FLOAT_ADD_ORDERS` has the other 684:
- every `.sem`: none, `.relaxed`, `.acquire`, `.release`, `.acq_rel` (`red` takes no `.acquire` and no `.acq_rel`);
- every scope: none, `.cta`, `.cluster`, `.gpu`, `.sys`;
- generic, global, shared and shared::cta memory (the f32 vectors in generic and global only: ptxas refuses them in shared memory).

No `.sem` is `.relaxed` and no scope is `.gpu`; `.cluster` orders as `.gpu` here. `add_components` in `emu/ptx_inline.h` puts a release
fence before the first component and an acquire fence after the last, as the `.sem` says. The forms of shared::cluster are rank 4 of the gap list.

`add_components` also takes a `__shared__` variable with a size of its own as the block's shared memory. Before, every shared form (also the
116 of `FLOAT_ADDS`) on such a variable stopped with "outside this block's registered shared window"; only the launch's dynamic region worked.
The shared cases here add to a `__shared__` array.

[forms.py](forms.py) makes one case for each of the 800, as one block of 32 lanes:
- **Lanes 0-15** each add to a word of their own, with edges (zeros of both signs, subnormals, the largest finite numbers, infinities, quiet and
  signalling NaNs, one and one ulp above) and mixed bits.
- **Lanes 16-31** all add to one word, with addends whose sums are exact in any order. Their 16 old values are kept sorted, as a multiset.

**GB10:** CUDA 13.5 (V13.5.79), sm_121, driver 580.196.07, built and run with `gb10-probe` as gpuq gate jobs 3066, 3074 and 3075, three
equal runs (627,200 bytes, sha256 e88e3c72). [gb10.txt](gb10.txt) has the SHA-256 of the four parts of each case: the olds of the own words and
of the one word, and the own words and the one word after. `check.py` also works them out by a rule, and the GB10 is that rule:
- each component rounds to nearest even, with subnormal numbers;
- every NaN comes out as all ones but the sign;
- f32 in global memory (also through a generic address) takes subnormal inputs as zeros and gives none.

| Test | What |
|---|---|
| `inline_ptx_atom_float_orders` | the 800 spellings in 3 orders of warps and blocks: the bytes of the GB10 |
| `inline_ptx_atom_float_orders_faults` | four faults, each caught where the rule says: no new spellings in the translator (the program is refused); rounding toward zero; a lost update (the add drops what was there); the wrong lane of a vector or pair |

A synthetic CPU test: it holds values, rounding, atomicity at one word and the lanes of vectors, and claims nothing about a device's memory order or
timing.
