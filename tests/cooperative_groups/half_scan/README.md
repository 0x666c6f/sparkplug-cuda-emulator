# Binary16 scans over tiles and coalesced groups

`inclusive_scan` and `exclusive_scan` of `__half` with `plus`, `less` and `greater` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups (every prefix mask `~0u >> j` and 32 irregular masks). The inputs include signed zeros, the largest finite values, infinities, NaNs with payloads, subnormals and rounding cases, and hashed bit patterns.

The oracle reproduces CUDA's order: tiles and a full coalesced group combine by an xor butterfly, each lane computing op(own, partner), so lanes can keep different signed zeros or NaNs; a partial coalesced group broadcasts the inclusive scan of its last lane. Scans combine at strides 1, 2, 4 and so on as op(own partial, earlier partial); an exclusive scan gives rank 0 +0. Sums are computed in double precision and rounded to nearest even, which is exact for one addition; a NaN sum is 0x7fff.

The control flips bit 0 of the rank-0 value; the oracle predicts which words change (3,463 of them) and every other word must stay. `check.py` compares both captures with that oracle, then runs the emulator under ascending, descending and seeded block and warp schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2392):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o half_scan
./half_scan > gb10.bin
./half_scan fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | f4d491323c4dfcfa426486ce44d7d20919b05071b20b09d7c90b7bda417326b2 |
| gb10-control.bin | 90,112 | 03ac22a53eda04f44d497f5a4902caebec7588503de5ed7d284765422de159b7 |
