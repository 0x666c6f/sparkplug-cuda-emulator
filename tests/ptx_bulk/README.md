# Bulk copies, tiles of tensors, bulk reductions and mbarriers with transactions

[docs/PTX_BULK.md](../../docs/PTX_BULK.md) has the rules. [replay.cu](replay.cu) and [tensors.cu](tensors.cu) are one source each for `nvcc` and for the emulator, by way of [inline_ptx.py](../../tools/inline_ptx.py).

| Part of `check.py` | What it holds | Bytes |
|---|---|---|
| `states` | 4,096 drawn programs of 48 steps at one barrier: all arrivals, transactions and waits, with counts and bytes up to 1,048,575. Each state, pending count and answer | 3,145,728 |
| `copies` | 1,444 copies: every size to 208 bytes in both directions, all 648 pairs of ignored ends that leave a byte of 16, 32 or 48, 640 byte masks, and a source that changes right behind `wait_group.read` | 762,432 |
| `reductions` | 28 operations on 6.7 million pairs: special numbers with each other, for 16 bits also with every number or one in seven, and numbers with close exponents | 16,805,888 |
| `cluster` | 11 launches of four clusters with four blocks: in six rounds each block brings bytes into the next one from global memory and from its own, one block sends to those of a mask, all reduce into one, and each lane has an `st.async` and a `red.async` | 788,480 |
| `loads` | 3,600 drawn tiles into shared memory: one to five dimensions, all types that are not packed, steps, swizzles, interleaves, `gather4`, both fills, places outside of the tensor, and 13 maps that are parameters. All 5,120 bytes around each | 18,498,752 |
| `stores` | 1,200 tiles out of shared memory and 2,900 reductions: each legal pair of operation and type, a third of the operands special numbers. All 8,192 bytes around each tensor | 33,587,488 |
| `maps` | 1,500 maps whose fields `tensormap` changes to those of another one, in shared or in global memory, or whose rank alone grows. Then a tile by the new map | 7,680,096 |
| `tiles_cluster` | 120 clusters of four blocks: one tile for the blocks of a mask, and one from each block into the next one | 2,949,152 |
| `faults` | 16 changes of the PTX, one at a time. Each shows in the digests of its part, or stops | |
| `names` | 19,059 names: 1,460 taken as by `ptxas`, 257 that `ptxas` takes but PTX ISA 9.5 does not have refused with their reason (`isa()` of forms.py), 17,342 others refused as by `ptxas` | |
| `stops` | 37 cases that must stop, with their words, and 9 beside them that must not | |
| `races` | 15 cases under the race check, among them reads of the destination that come too early | |

The first eight run in three orders of the blocks. One GB10 (`sm_121a`, CUDA 13.5) gave the digests of [gb10.txt](gb10.txt) on 29 December 2026, twice the same. With a CUDA toolkit and a GB10, from this folder:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay -lcuda
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a tensors.cu -o tensors -lcuda
mkdir out && for part in states copies reductions cluster; do ./replay $part out/$part; done
for part in loads stores maps tiles_cluster; do ./tensors $part out/$part; done
python3 -IB check.py digests out     # the lines of gb10.txt
python3 -IB forms.py ptxas           # writes names.txt
```

Before that, 768,000 steps of other programs at a barrier were compared with the rule, and none differed. Of tiles, 10,179 others were. Not compared: time, `fence.proxy`, and the ignored bytes of `.ignore_oob`.
