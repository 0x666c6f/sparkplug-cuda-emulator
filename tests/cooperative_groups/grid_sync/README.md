# Grid synchronization in a cooperative launch

Eight blocks of 64 threads run under `cudaLaunchCooperativeKernel`. Each thread
writes a word, `grid.sync()`, then reads the word of a thread in another
block, over three generations of the barrier. The split barrier follows:
words written before `barrier_arrive()` are read after `barrier_wait()`.
The records also hold `is_valid()`, `size()` and `thread_rank()`.

CUDA 13.5 stores the grid workspace pointer over the type field of
`thread_group`, so `get_type()` of the grid reads 0 while the static `id`
is 3, and a copy sliced to `thread_group` reports size 0 and rank 0 and
synchronizes nothing. GB10 shows exactly this and the emulator matches it.

The control flips one bit of the word thread 0 writes before the first
barrier; the oracle predicts every read it reaches. On the CPU, `grid.sync()`
in an ordinary launch must stop with a diagnostic, where the device traps.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures. The fixture
uses the emulator's `<cooperative_groups.h>`, the header the CUDA build includes.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2351):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o grid_sync
./grid_sync > gb10.bin
./grid_sync fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 24,576 | 35b5b739690ff4661c4a6aefe374428bb6221985a8ffd3e9423f084ac2d8e45d |
| gb10-control.bin | 24,576 | 3a9fe008948380b8a051474c47a9df803bbb303e0f3b77e3da6ac39c95b9b664 |
