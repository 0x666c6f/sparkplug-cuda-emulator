# Signed 32-bit default-operator scans over tiles and coalesced groups

The overloads `cooperative_groups::inclusive_scan(group, value)` and
`exclusive_scan(group, value)` without an operator, with `int` values, run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups.
The masks are every prefix `~0u >> j` (cardinalities 32 down to 1) and 32
irregular masks. The inputs include both limits, -1, alternating limits and hashed words, so
most prefixes overflow and wrap. Rank 0 of an exclusive scan returns 0. Each lane
writes its input, rank, group size and both prefixes as little-endian 32-bit
words; lanes outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (3,300 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2338):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_scan_default
./signed_scan_default > gb10.bin
./signed_scan_default fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 56,320 | 6d141eb14b8027a91bb3dfb2fae0af1144e5b7db31520a2bd36b6006c4a6d7fe |
| gb10-control.bin | 56,320 | f1fef3ce5ba4e8a3bab72708400e258304fe3eefb0c65555796ddf5580292f9d |
