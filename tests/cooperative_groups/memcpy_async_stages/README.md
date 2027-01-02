# wait_prior over memcpy_async stages

Four `memcpy_async` batches are in flight at once. Region k is read only
after `wait_prior<3 - k>` (`wait` for the last), when CUDA guarantees that
batch k has landed. The pipeline runs on the whole block and on each
32-thread tile, over three rounds; regions outside the copies keep their
fill. The control flips one source bit.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures. The fixture
uses the emulator's `<cooperative_groups/memcpy_async.h>`, the header the CUDA build includes.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2354):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o memcpy_async_stages
./memcpy_async_stages > gb10.bin
./memcpy_async_stages fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 12,288 | 261e932f7bccb8558d880473e390e1b5b0e71c1e4c423b4e10c38b9b49e2c72f |
| gb10-control.bin | 12,288 | 5892a951813a812ae1e57f8cd7aef0be683707113c775f6ec7f3f17e2af24f8d |
