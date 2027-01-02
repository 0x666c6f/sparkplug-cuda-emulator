# Cubemap Trap-mode negative-X reads

Standalone installed-consumer fixture (`surface_cubemap_trap_x_low_read_installed`) for `surfCubemapread` with `cudaBoundaryModeTrap` below the first column on a
`cudaSurfaceTypeCubemap` surface of six 3 x 3 `uint32_t` faces. `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2418, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge cell (X = 0 B, Y = 1, face 1) and the out-of-range coordinates (X = -4 B, Y = 1, face 1), (X = -8 B, Y = 1, face 1), (X = -2147483648 B, Y = 1, face 1). Each pointer-out and value-return read runs alone and must trap: error 700 on GB10, the emulator's `surface boundary trap` abort.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeTrap` behaviour,
   then compares every emulator field with it.
3. **Controls:** Zero and Clamp substitutions at the same coordinates do not trap, match GB10 and are rejected by the Trap expectation. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_cubemap_trap_x_low_read_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.
