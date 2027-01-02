# labeled_partition of tiles and coalesced groups

`labeled_partition` with `int`, `short`, `long long` (labels that differ only in the high word) and pointer labels runs on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups (every prefix mask `~0u >> j` and 32 irregular masks). Each partition records its size, rank, meta rank and size, `ballot`, `any`, `all`, `shfl`, `shfl_up`, `shfl_down`, `sync` and `match_any`. Partitions are numbered by their lowest lane, and `meta_group_size` counts the distinct labels in the parent.

The control flips bit 0 of the parent's rank-0 value. The independent oracle predicts which words change
(1,798 of them) and every other word must stay. `check.py` compares both
captures with that oracle, then runs the emulator under ascending,
descending and seeded block and warp schedules and requires byte equality
with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2386):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o labeled_partition_tiles
./labeled_partition_tiles > gb10.bin
./labeled_partition_tiles fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 180,224 | 9e8473a6f1706b85ecd256b9fa9ba7063fda01093938922919f2c349c03637fe |
| gb10-control.bin | 180,224 | 0c7d1d7604324b79f5e78f7f167d536d7a26b9df963fe66a5788848e6e7da7f2 |
