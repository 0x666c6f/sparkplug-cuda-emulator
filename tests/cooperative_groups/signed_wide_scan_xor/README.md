# Signed 64-bit XOR scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`bit_xor<long long>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64
coalesced groups. The masks are every prefix `~0u >> j` (cardinalities
32 down to 1) and 32 irregular masks. The inputs include `LLONG_MAX`, `LLONG_MIN`, values at
the 32-bit word boundary, all-ones words, alternating limits and hashed
words. Rank 0 of an exclusive scan returns 0. Each lane writes its input,
rank, group size and both prefixes as little-endian 32-bit words; lanes
outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (3,300 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2322):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_wide_scan_xor
./signed_wide_scan_xor > gb10.bin
./signed_wide_scan_xor fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | 7fceef2629c79eafe811d43d6228753a1654bb992243162c00a10e3dd9527262 |
| gb10-control.bin | 90,112 | 76aa1956e3c843a5ec1a0b00ea352ae7cab92d46cf3f91420846e23cbf7729de |
