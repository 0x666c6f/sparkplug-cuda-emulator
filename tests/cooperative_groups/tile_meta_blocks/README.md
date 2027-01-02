# Tile metadata in blocks of 1, 3 and 5 warps

`tiled_partition<N>` of blocks of 32, 96 and 160 threads, for every N from 1 to 32, records rank, size, `meta_group_rank`, `meta_group_size` and `num_threads`, the metadata of `tiled_partition<N / 2>` of that tile, a dynamic `tiled_partition(block, N)` through `thread_group`, and the free functions `thread_rank` and `group_size`; every tile also synchronizes.

The control launches the 3-warp case with 4 warps. The independent oracle predicts which words change
(2,112 of them) and every other word must stay. `check.py` compares both
captures with that oracle, then runs the emulator under ascending,
descending and seeded block and warp schedules and requires byte equality
with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2386):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o tile_meta_blocks
./tile_meta_blocks > gb10.bin
./tile_meta_blocks fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 92,160 | a622e1f4cf0dc3e5ef8a371e950653182ab8fe92aa79bcfe327d8ee742b73464 |
| gb10-control.bin | 92,160 | 6dea8d57350570b64b3f227f77032c77e5a419487de999e86e70e7824f745d54 |
