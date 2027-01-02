# match_any and match_all over six value types

`match_any` and `match_all` compare `int`, `unsigned`, `long long`, `unsigned long long`, `float` and `double` on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced groups (every prefix mask `~0u >> j` and 32 irregular masks). Equality is bitwise: +0 and -0 differ, NaNs with different payloads differ, and 64-bit values that differ only in the high word differ. One case in four gives every lane the same value, so `match_all` succeeds; masks are in group rank order.

The control moves rank 0 to the next pool value. The independent oracle predicts which words change
(10,918 of them) and every other word must stay. `check.py` compares both
captures with that oracle, then runs the emulator under ascending,
descending and seeded block and warp schedules and requires byte equality
with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2386):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o match_types
./match_types > gb10.bin
./match_types fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 225,280 | 7b95ee040c17a5f936a0e9fe3b19e1f40193c63cf8f3133691370c8e82b0f3a6 |
| gb10-control.bin | 225,280 | 71012c56505a969c8fda168bd485af89ee8ac137dccc120d2632dd350f1f223b |
