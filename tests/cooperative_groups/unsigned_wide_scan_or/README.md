# Unsigned 64-bit OR scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`bit_or<unsigned long long>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64
coalesced groups. The masks are every prefix `~0u >> j` (cardinalities
32 down to 1) and 32 irregular masks. The inputs include `ULLONG_MAX`, 0, values at
the 32-bit word boundary, all-ones words, alternating limits and hashed
words. Rank 0 of an exclusive scan returns 0. Each lane writes its input,
rank, group size and both prefixes as little-endian 32-bit words; lanes
outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (579 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2322):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o unsigned_wide_scan_or
./unsigned_wide_scan_or > gb10.bin
./unsigned_wide_scan_or fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | 30d2da3db847c61f64b47452de4e1d8f1b68b68f73c923bedcd8d6625f225dae |
| gb10-control.bin | 90,112 | c443699b12aa66ec1570d01d206919856d921da50207fc7b22ca13b4f559ba0c |
