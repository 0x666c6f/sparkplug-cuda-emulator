# Shuffles of wide and aggregate values

`shfl`, `shfl_up` and `shfl_down` move `double` (including NaN payloads and signed zeros), `long long`, a 16-byte and a 32-byte aggregate on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups (every prefix mask `~0u >> j` and 32 irregular masks). Sources and offsets vary by rank; offsets past the group return the caller's own value.

The control flips bit 0 of the rank-0 value. The independent oracle predicts which words change
(6,000 of them) and every other word must stay. `check.py` compares both
captures with that oracle, then runs the emulator under ascending,
descending and seeded block and warp schedules and requires byte equality
with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2386):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o shfl_types
./shfl_types > gb10.bin
./shfl_types fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 585,728 | fe980a1cb251afa5e323dca38a928a4e180879cbe63099d8ed7b7597e213197c |
| gb10-control.bin | 585,728 | c223b5294134e32802e3075efb2bee022944426496ed34c399a7746797ab542b |
