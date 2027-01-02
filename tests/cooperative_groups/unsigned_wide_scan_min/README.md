# Unsigned 64-bit minimum scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`less<unsigned long long>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64
coalesced groups. The masks are every prefix `~0u >> j` (cardinalities
32 down to 1) and 32 irregular masks. The inputs include `ULLONG_MAX`, 0, values at
the 32-bit word boundary, all-ones words, alternating limits and hashed
words. Rank 0 of an exclusive scan returns 0. Each lane writes its input,
rank, group size and both prefixes as little-endian 32-bit words; lanes
outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (1,363 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2322):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o unsigned_wide_scan_min
./unsigned_wide_scan_min > gb10.bin
./unsigned_wide_scan_min fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | d0c6f3e4f7c5d229e279d97005b61c52f99408c1a03a821e7dae8785e3ec4780 |
| gb10-control.bin | 90,112 | 17435722d128e465c9b41e1e33c4db14666cd01feaf94a80d431e9019098a420 |
