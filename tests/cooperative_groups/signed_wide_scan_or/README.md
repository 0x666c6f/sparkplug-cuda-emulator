# Signed 64-bit OR scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`bit_or<long long>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64
coalesced groups. The masks are every prefix `~0u >> j` (cardinalities
32 down to 1) and 32 irregular masks. The inputs include `LLONG_MAX`, `LLONG_MIN`, values at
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
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_wide_scan_or
./signed_wide_scan_or > gb10.bin
./signed_wide_scan_or fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | 4df129f62703c5b8c606d62ac84e4dfbc14a8606e5b2c0114573b90740ca50a5 |
| gb10-control.bin | 90,112 | c115288621e5c58dfd0d57ea697928aa9c38b1ba81d3913f77f38bba95de1cdc |
