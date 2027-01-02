# memcpy_async issued by tiles and coalesced groups

Tiles of width 1, 2, 8 and 32, a sparse coalesced group in each warp and
the whole block each copy into their own 128-byte shared slot, with a
16-byte aligned size (on tiles, lanes past the remainder repeat the last
segment, as in CUDA) and with a plain byte count that takes the 2-byte
path. All 64 slots are recorded after each copy. The control flips one
source bit in slot 2.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures. The fixture
uses the emulator's `<cooperative_groups/memcpy_async.h>`, the header the CUDA build includes.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2354):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o memcpy_async_tiles
./memcpy_async_tiles > gb10.bin
./memcpy_async_tiles fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 344,064 | 0202f205fcb7968d39c9cd4af042918e8a21c4ca82f6c296d64c103a21e9b548 |
| gb10-control.bin | 344,064 | 63e369ac7011b54ea59f525477aa46b19fa6b1d776e8392cb125ad44d5aa6eeb |
