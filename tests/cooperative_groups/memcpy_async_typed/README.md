# memcpy_async with typed pointers and aligned sizes

38 cases copy with `int*`, `double*` and a 16-byte aligned struct pointer, with
`void*` and 4-, 8- and 16-byte aligned sizes, and with the element-count
overload for `short`, `int` and `char`, also with aligned layouts. The
aligned size is a local `template <size_t N>` type, the shape CUDA accepts
for `cuda::aligned_size_t<N>`.

As in CUDA 13.5, a hint of 4, 8 or 16 bytes copies only whole segments and
leaves a shorter remainder untouched; the element-count overload copies
the smaller count. The control flips one source bit.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures. The fixture
uses the emulator's `<cooperative_groups/memcpy_async.h>`, the header the CUDA build includes.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2354):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o memcpy_async_typed
./memcpy_async_typed > gb10.bin
./memcpy_async_typed fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 6,688 | 98e709a7af3dba81b8de7f94b413968e1172a11e4b043a37a00d1fcb9d98b367 |
| gb10-control.bin | 6,688 | 3195984bd807b7e569b3ff500a04161d9c519bcdbc21e118a3c371a5cad1b8f1 |
