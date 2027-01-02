# Binary64 sum scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`plus<double>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups.
The masks are every prefix `~0u >> j` (cardinalities 32 down to 1) and 32
irregular masks. The inputs include signed zeros, the smallest subnormals, the largest finite
values, infinities, quiet and signaling NaNs with payloads, values that round
(0.1, -0.3, 1 + k ulp) and hashed bit patterns. Rank 0 of an exclusive scan returns 0. Each lane
writes its input, rank, group size and both prefixes as little-endian 32-bit
words; lanes outside a coalesced group keep their guard words.

The oracle follows CUDA's scan order (at stride s, rank r computes
op(own partial, partial of rank r - s)). For binary64 addition it uses the
GB10 NaN rule measured in this capture: a NaN second operand wins, else the
first operand's NaN, quieted; invalid sums such as inf + -inf give
0xfff8000000000000.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (1,787 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2338):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o fp64_scan_add
./fp64_scan_add > gb10.bin
./fp64_scan_add fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | c9c90d66ebd8ae26160b659d654701dc39ab11ceb46800d382909c5186b75711 |
| gb10-control.bin | 90,112 | 69eea68da52c98338797c3db80328be51c66406bec7d1127629f115460f7e749 |
