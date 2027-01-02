# memcpy_async with byte counts

A thread block copies with `memcpy_async(group, void*, const void*, size_t)`
then `wait(group)`, over 336 combinations of destination offset (0, 1, 2,
3, 4, 8), source offset (0, 1, 2, 4, 5, 8, 12) and size (0 to 100 bytes),
into shared memory (cp.async where the alignment allows) and into global
memory (inline copies). Every byte of a 144-byte window is recorded, so
bytes outside the copy must keep their fill.

The oracle follows CUDA 13.5's dispatch: the alignment is the lowest set
bit of (src ^ dst) & 15, a 2-byte alignment copies count // 2 shorts and
drops an odd last byte. Where both addresses are odd and that alignment is
2, the device traps on a misaligned address (GB10 job 2352 reports it); the
capture skips those combinations and the emulator must stop with a
diagnostic. The control flips one source bit.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures. The fixture
uses the emulator's `<cooperative_groups/memcpy_async.h>`, the header the CUDA build includes.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2352):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o memcpy_async_bytes
./memcpy_async_bytes > gb10.bin
./memcpy_async_bytes fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 96,768 | dcaf6b2930784bcef63a0e8e36d863a507da1b4ff08927846f64d45052dd3e50 |
| gb10-control.bin | 96,768 | b5d82514cf94ce4bc21dfc67cce8371d9c912ef76bb44db3688a6e04790054d9 |
