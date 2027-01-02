# Bulk copies, tiles of tensors and transactions of an mbarrier

A bulk copy moves many bytes with one instruction of one lane, while the block does something else. An `mbarrier` with transactions counts the bytes that have come. A GB10 (`sm_121a`) has both, and
[the translator for inline PTX](INLINE_PTX.md) takes them as `ptxas` 13.5 does. All results below are [those of a GB10](../tests/ptx_bulk/README.md).

| Instruction | What there is |
|---|---|
| `cp.async.bulk` | Global memory to `shared::cta`, with or without `.ignore_oob`, and to `shared::cluster`, with or without `.multicast::cluster`. `shared::cta` to `shared::cluster`. `shared::cta` to global memory by `.bulk_group`, with or without `.cp_mask`. A cache policy as `.L2::cache_hint` where PTX has it |
| `cp.async.bulk.commit_group`, `wait_group`, `.read`, `.sync_restrict::proxy::async`, `prefetch.L2.global` | All |
| `cp.reduce.async.bulk` | 28 operations and types into global memory, 12 into `shared::cluster` |
| `st.async` with an mbarrier | With or without `.weak`, with `.shared::cluster` before or after the mbarrier or with generic addresses of 64 bits. One, two or four words of 32 bits, one or two of 64, one of 128 |
| `red.async.relaxed.cluster` with an mbarrier | The 12 of bulk reductions, and `.add.s64`. With `.shared::cluster` before or after the mbarrier, or generic addresses of 64 bits |
| `st.async` and `red.async` to global memory | `.release.gpu`, `.release.sys`, `.mmio.release.sys`, with `.global` or a generic address: stores of 16, 32 and 64 bits, and `add` of `u32`, `s32`, `u64`, `s64`. A GB10 makes them the strong stores and adds of `st.release` and `red.release` ([tests](../tests/ptx_async_forms/README.md)) |
| `mbarrier` | `init`, `inval`, `arrive` and `arrive_drop` with a count and `.expect_tx`, `expect_tx`, `complete_tx`, `test_wait`, `try_wait`, with `.parity`, `.phase_type` and the report of the phase, `check_layout`, `pending_count`. Every order and scope that `ptxas` takes, and arrivals at another block of the cluster |
| `cp.async.bulk.tensor` | One to five dimensions. Global memory to `shared::cta`, also `.tile::gather4`, and to `shared::cluster`, with or without `.multicast::cluster`. `shared::cta` to global memory by `.bulk_group`. `prefetch.tensor` |
| `cp.reduce.async.bulk.tensor` | `add`, `min`, `max`, `inc`, `dec`, `and`, `or`, `xor`, for the types that a GB10 has them for |
| `tensormap.replace.tile`, `tensormap.cp_fenceproxy`, `prefetch.tensormap` | All 11 fields and the allocation class, in shared and in global memory |
| `tensormap.query.alloc_class_large` | In shared, global and constant memory and in parameters |
| `fence.proxy.alias`, `fence.proxy.async`, `fence.proxy.tensormap::generic`, `fence.mbarrier_init` | Accepted |

## The word of an mbarrier

| Bits | What |
|---|---|
| 63 | The parity of the phase |
| 43 to 62 | 2²⁰ less the arrivals that are missing |
| 21 to 41 | 2²¹ less the bytes that are missing. They can be less than 0: more have come than anyone has expected so far |
| 1 to 20 | 2²⁰ less the arrivals that each phase expects |
| 0 | 1 in `layout::v1` |

- **A phase ends when no arrival and no byte is missing,** whichever comes last. Bytes may come before anyone expects them.
- **A state** is the upper half of the word before the instruction, over 32 zeros. PTX leaves the lower half open, and [a GB10 can have other bits there](PTX_MBARRIER.md#why-opaque-states-stay-local), so only hand it to a wait or to `pending_count`. `mbarrier.pending_count` of a state without a missing arrival is 2²⁰ and not 0.
- **More than 1,048,575 bytes** too few or too many stop, and so do more arrivals than are missing. A GB10 stops too.
- **`layout::v1` works like `layout::v0`** on an `sm_121a`: the same states and the same answers of each wait. Its report of the phase is always 0, so the conditional phase ends with the primary one: only two kinds of instruction write a report. `ptxas` refuses copies with `.mbarrier::report::validity` for an `sm_121a`, and `fabric` needs several GPUs and is not here. PTX counts up to 511 arrivals in it, and more stop here.

## What the copies do

- **They come late.** A copy into shared memory comes when a lane waits at its barrier, in one piece or in two and in a drawn order, and at the latest when the block ends. Until then the destination has the pattern 0xA5. So a kernel that reads too early, or
  expects too few bytes, shows it.
- **A copy to global memory** reads its source at `wait_group` or `wait_group.read`. It writes at `wait_group`, or when the lane ends. A lane that ends without one of the two waits stops.
- **`.ignore_oob`:** the ignored bytes are not read, and 0xA5 stays in their place. PTX leaves them open. On a GB10 they had what the source had.
- **Bytes that are no multiple of 16** stop. A GB10 leaves out the rest, and then its barrier never completes. A size of 0 does nothing. An address that is no multiple of 16 stops in both.
- **The barrier must be in the block that gets the bytes.**

## Reductions

Whole numbers wrap around. `inc` gives 0 if what is there is not less than the operand, else one more. `dec` gives the operand if what is there is 0 or more than the operand, else one less.

- **Sums of FP32, FP64, FP16 and BF16** are rounded to nearest even and keep subnormal numbers, also `add.f32` without `.noftz`.
- **A NaN** comes out as 7fffffff or 7fff. For FP64 it is the NaN that comes, else the one that is there, with every bit and not made quiet. ∞ − ∞ is fff8000000000000.
- **`min` and `max`** of FP16 and BF16 take the number if one of two is a NaN, and −0 is less than +0.

## Tiles of tensors

`cuTensorMapEncodeTiled` writes a tensor map: where a tensor is, its sizes and strides, and the box that one copy moves. An instruction names a map and the place where the box starts.

- **Order in shared memory:** row after row, dimension 0 innermost. Element strides leave out elements in all dimensions but the first. The barrier hears of the whole box, also of what is outside of the tensor.
- **Outside of the tensor** the box gets zeros, or with `CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA` the halfword 7ff7 again and again. A place may be negative.
- **With a swizzle** each row starts 32, 64 or 128 bytes behind the one before it, and what a shorter box leaves free there keeps its bytes. Bits of the address in shared memory then change others:

| Swizzle | Bits |
|---|---|
| `32B` | 4 by 7 |
| `64B` | 4 by 7, 5 by 8 |
| `128B` | 4 by 7, 5 by 8, 6 by 9 |
| `128B_ATOM_32B` | 5 by 7, 6 by 8 |
| `128B_ATOM_32B_FLIP_8B` | 5 by 7, 6 by 8, 3 by 7 |

- **With an interleave** dimension 0 counts slices of 16 or 32 bytes, and its element stride counts too. In shared memory the last dimension stands before the one before it, and of that one there is a single place, whatever the box says.
- **TF32** is rounded to nearest even on its way into shared memory, and a NaN becomes 7fffe000. FP32 with FTZ comes unchanged.
- **Into `shared::cluster`** a GB10 copies by a routine of its own, also with a multicast. This one does not round TF32, and stops at the two swizzles with atoms of 32 bytes. So does the emulator.
- **Out of shared memory** what is outside of the tensor is not written. Without an interleave dimension 0 ends with the 16 bytes that its last element is in, so up to 15 bytes behind a row are written too.
- **Reductions** take the type of the map: whole numbers of 32 bits have all operations (`inc` and `dec` only `UINT32`), `UINT64` has all but these two, `INT64` has `min` and `max`, FP16 and BF16 have `add`, `min` and `max`, and FP32, TF32 and FP64
  have `add`. The numbers are those of the section above. The two FTZ types take subnormal numbers as 0, and give 0 for them.
- **`tensormap.replace`** gives the map that the driver makes for the new value. The value for `rank` is one less than the number of dimensions, and those of `elemtype` are of PTX, which counts from `FLOAT64` on in another order than `CUtensorMapDataType`.
  A map of TF32 stays one of TF32: FP32 as its new type changes nothing, and another type stops.
- **The allocation class** is small after a new `global_address`, unless the instruction has `.alloc_large` or `.alloc_same`. It changes nothing for a copy here: a tile stops at whatever is not bound, also where the class is large.
- **`tensormap.cp_fenceproxy`** needs all lanes of the warp.

These stop in the emulator, as on a GB10: a tile in shared memory that is not at a multiple of 128 bytes, a map that is not at a multiple of 64, a map in shared memory, a map of another rank, a place in dimension 0 that is no multiple of 16 bytes, a tile out of shared
memory that starts before its tensor or has the swizzle with a flip, `128B_ATOM_64B`, `INTERLEAVE_16B` with a swizzle, `INTERLEAVE_32B` without `SWIZZLE_32B`, a `gather4` whose box has several rows, and a reduction that the type does not have.

## What is not there

| Missing | What happens |
|---|---|
| `im2col`, `tile::scatter4`, `gather4` with a multicast, `cta_group`, `override`, `prefetch` with `evict_last` | Refused by the translator, as `ptxas` does for an `sm_121a` |
| Maps of the packed types `16U4` and `16U6` | A copy with one stops. No GB10 result is there |
| The bits of a tensor map | Those of the emulator, not of a device. Only `cuTensorMapEncodeTiled` and `tensormap.replace` may write them |
| `st.async` with `.mbarrier::report::validity`, 32-bit generic addresses, offsets on the global forms | Refused by the translator |
| 257 spellings of `st.async` and `red.async` that `ptxas` 13.5 takes but PTX ISA 9.5 does not have | Refused, each with its reason ([tests](../tests/ptx_async_forms/README.md)). On a GB10, `red.async` to global memory with `min`, `max`, `inc`, `dec`, `and`, `or` or `xor` adds, and `st.async` to global memory without an order or with `.weak` stores nothing |
| A missing `fence.proxy` | Not found. The emulator has one path to memory |
| The end of one `__shared__` variable with a size of its own | Barriers and buffers can be [in such variables](../tests/shared_variables/README.md), but a copy that runs from one into the next is not noticed. The race check stops at them: it knows copies in dynamic shared memory only |
| Time, and the order in which a device moves the bytes | Nothing is said about it |

**Under the race check** a copy from global memory to the block's own memory is a write that only who has seen the phase end is behind, and a read of the destination while it is on its way stops. The same goes for tiles. The check does not know copies to global memory, between blocks,
`st.async` and reductions: it stops at them.
