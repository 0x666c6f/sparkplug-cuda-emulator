# st.async and red.async in the spellings that tests/ptx_bulk did not have

[forms.cu](forms.cu) is one source for `nvcc` and for the emulator, by way of [inline_ptx.py](../../tools/inline_ptx.py). It has 255 cases, one launch each:

| Part of `check.py` | What it holds |
|---|---|
| `global` | 90 cases to global memory, 256 threads each: `st.async.{release.gpu, release.sys, mmio.release.sys}` with `.global` and with a generic address, of `b16 u16 s16 b32 u32 s32 f32 b64 u64 s64 f64` (each thread its own element), and `red.async` of the same orders with `add.{u32, s32, u64, s64}` (four threads into each of eight words). The 2,048 bytes around them |
| `cluster` | 165 cases in a cluster of two blocks: the 32 lanes of block 0 into the shared memory of block 1, which waits at its mbarrier for the bytes. `st.async` with and without `.weak`, with `.shared::cluster` before or after the mbarrier and with generic addresses from `__cluster_map_shared_rank`, in the 21 types and vectors, `.b128` among them. `red.async.relaxed.cluster` with the 13 operations, `add.u64` and `add.s64` among them, in the same three places. Lanes that share a word of `inc` or `dec` share a bound, so that their order does not change the result |
| `faults` | 4 changes of the PTX, one at a time: each changes the digest of its case and of no other |
| `defects` | The GB10 results of [ptxas_probe.cu](ptxas_probe.cu), kept in [gb10_ptxas.txt](gb10_ptxas.txt): why the translator refuses 257 spellings that `ptxas` takes |

One GB10 (`sm_121a`, CUDA 13.5, gpuq gate 2641, two runs the same) gave the digests of [gb10.txt](gb10.txt): the first 16 hex digits of the SHA-256 of the 2,048 bytes each case leaves. With a CUDA toolkit and a GB10, from this folder:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a forms.cu -o forms -lcuda
mkdir out && ./forms global out/global && ./forms cluster out/cluster
python3 -IB check.py digests out     # the lines of gb10.txt
```

## What ptxas takes and PTX does not have

PTX ISA 9.5 has `st.async` and `red.async` to global memory only with `.release` at `.gpu` or `.sys` (9.7.10.12, 9.7.15.7), `.mmio` only with `.sys`, and `red.async` there only as `add` of `u32`, `s32`, `u64`, `s64`. With an mbarrier, `st.async` has no scope. `ptxas` 13.0 and 13.5 take more for an `sm_121a` (and for `sm_100a`, `sm_103a`, `sm_110a`, `sm_120a`), and the SASS of the others is not what the name says:

| Spelling that ptxas takes | SASS for sm_121a | GB10 (gate 2640) |
|---|---|---|
| `red.async.{relaxed,release}.{gpu,sys}`, `.mmio.release.sys`, to global memory, with `min`, `max`, `inc`, `dec`, `and`, `or`, `xor` | `REDG.E.ADD` for every operation | Adds: 27 of 27 cases give `old + value`, none the operation |
| `st.async.global`, `st.async.weak.global` (and without `.global`) | Nothing | The memory stays as it was: 22 of 22 |
| `st.async.{gpu,sys}.global` (no order) | `STG.E.STRONG` | Stores, but it is not PTX |
| `red.async.relaxed.{gpu,sys}` to global memory with `add` | `REDG.E.ADD` | Adds, but it is not PTX |
| `st.async.cluster` with an mbarrier | `STAS`, as without `.cluster` | Not measured; it is not PTX |

The translator refuses each of these 257 spellings and names the reason. `isa()` of [../ptx_bulk/forms.py](../ptx_bulk/forms.py) is the grammar of PTX ISA 9.5 on its own, and the `names` test of [../ptx_bulk](../ptx_bulk/README.md) checks that the translator takes exactly what `ptxas` takes and that grammar has. `ptxas` refuses the 8-bit stores to global memory that PTX has, so the translator does too.

`gb10_ptxas.txt` is one process a case: memory `0x8012f0f5` (and `0x92345678` after it), value `0x00000f3c` (`0x8000000100000f3c` for 64 bits), then the eight bytes at the place. `red` without `.async` is the control: it gives the operation. In an earlier run of the same program (gate 2623), `red.relaxed.gpu.global.add.u32` once ended with error 700; in gate 2640 it and six more runs of it gave the add.

## Not claimed

The order of `.release` and `.mmio` toward other threads: the emulator runs the store or add at once, in its one path to memory, which is as strong as any order. Time. Offsets on the global forms (the translator refuses them, as it does on `st.release` and `red.release`).
