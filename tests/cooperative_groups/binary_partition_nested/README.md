# Nested binary partitions

`binary_partition` of a tile or coalesced group, a second `binary_partition` of the result, a `labeled_partition` of that, and `tiled_partition(group, 2)` of the first partition, on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups (every prefix mask `~0u >> j` and 32 irregular masks). A uniform predicate keeps the parent's members with meta rank 0 of 1; otherwise false is meta rank 0 and true meta rank 1 of 2. A tiled partition no larger than its parent keeps the parent's meta rank and size.

The control flips bit 0 of the rank-0 value. The independent oracle predicts which words change
(1,112 of them) and every other word must stay. `check.py` compares both
captures with that oracle, then runs the emulator under ascending,
descending and seeded block and warp schedules and requires byte equality
with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2386):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o binary_partition_nested
./binary_partition_nested > gb10.bin
./binary_partition_nested fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 202,752 | 00782af9237601b1ba0b6f1160e1f1ca9889eb1d27695865184f08867a6f4b2b |
| gb10-control.bin | 202,752 | cbf1c343c73776a0f9e717ed13463b001152b0a64bbe6eb77b3508cc8c0bc98b |
