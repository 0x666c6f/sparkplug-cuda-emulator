# Bfloat16 reductions over tiles and coalesced groups

`cooperative_groups::reduce` of `__nv_bfloat16` with `plus`, `less` and `greater` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups (every prefix mask `~0u >> j` and 32 irregular masks). The inputs include signed zeros, the largest finite values, infinities, NaNs with payloads, subnormals and rounding cases, and hashed bit patterns.

The oracle reproduces CUDA's order: tiles and a full coalesced group combine by an xor butterfly, each lane computing op(own, partner), so lanes can keep different signed zeros or NaNs; a partial coalesced group broadcasts the inclusive scan of its last lane. Scans combine at strides 1, 2, 4 and so on as op(own partial, earlier partial); an exclusive scan gives rank 0 +0. Sums are computed in double precision and rounded to nearest even, which is exact for one addition; a NaN sum is 0x7fff.

The control flips bit 0 of the rank-0 value; the oracle predicts which words change (974 of them) and every other word must stay. `check.py` compares both captures with that oracle, then runs the emulator under ascending, descending and seeded block and warp schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2392):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o bf16_reduce
./bf16_reduce > gb10.bin
./bf16_reduce fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 56,320 | fe62ab2515755985faaf9911fcc8583be675a7d0718cc51014d1f7b7043cc027 |
| gb10-control.bin | 56,320 | 356e9551792775045a007a5f703b1f1497ae11dd58e9de00813ed2f716a82ca0 |
