# Async reduction exactness fixture

Each of four blocks contains one static 32-lane tile. Lanes contribute
the integers 1 through 32 using `cg::plus<unsigned>`. Both destinations
start at 7 and use device-scope unsigned `cuda::atomic_ref` on CUDA.
The fixture synchronizes the tile after each call before reading that
destination.

The four 16-byte output records each contain four little-endian 32-bit
words, in order: leading guard, store, update, trailing guard.
The store must overwrite its seed with 528. The update must add 528 to
its seed for a result of 535. The guard words vary by block. The independent
frozen reference has SHA-256
`7efc55bd5acd488194a4f5401a6affc80cb3a15399b2de7fd22b9637aa5ee77e`.

The emulator build calls the same `reduce_store_async` and
`reduce_update_async` with libcu++'s `cuda::atomic_ref` as the CUDA build.
The missed-update control, an argument the CUDA build refuses, skips
block 0's `reduce_update_async`. It leaves 7 there and preserves every other word.
Debug and Release matched the frozen bytes and rejected the fault in
ascending, descending and seeded:17 schedules. Run the same check with
`python3 -IB check.py /path/to/cpu-executable`.

## Installed replay

Configure this directory as a standalone CMake project. Set `CMAKE_PREFIX_PATH`
to a clean installed emulator prefix for the matching build mode.

```sh
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$consumer_build"
ctest --test-dir "$consumer_build" -V --no-tests=error
```

The fixture includes `<cuda/atomic>`: also set CUDA_EMULATOR_LIBCUDACXX
to a libcu++ include directory, such as `include/cccl` of a CUDA toolkit.

The CUDA path calls the public `reduce_store_async` and
`reduce_update_async` APIs. CUDA 13.5.79 compiled and linked it with
`nvcc -std=c++17 -O3 -arch=sm_121a -x cu fixture.cpp -o capture`.
## GB10 results

Spark A job 587 captured 64 bytes in one nonexclusive gate job capped
at two minutes. All four blocks stored 528 and updated to 535. All eight
guard words matched. The capture has the same SHA-256 as the unchanged
frozen reference and matched Debug and Release replay across all three
orders. The missed-update control failed in all six runs at block 0,
where the destination remained 7.

Run `python3 -IB check.py /path/to/cpu-executable gb10.bin` to validate
the retained capture and replay together.
