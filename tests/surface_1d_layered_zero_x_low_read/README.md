# 1D layered Zero-mode negative-X reads

Standalone installed-consumer fixture (`surface_1d_layered_zero_x_low_read_installed`) for `surf1DLayeredread` with `cudaBoundaryModeZero` below the first element on a
`cudaSurfaceType1DLayered` surface of 4 `uint32_t` words by 3 layers. `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2388, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge cell (X = 0 B, layer 1) and the out-of-range coordinates (X = -4 B, layer 1), (X = -8 B, layer 1), (X = -2147483648 B, layer 1). Pointer-out and value-return reads return exactly `00000000`.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeZero` behaviour,
   then compares every emulator field with it.
3. **Controls:** The Clamp substitution matches GB10 and is rejected by the Zero expectation. A one-bit change in each compared result must fail the comparison. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_1d_layered_zero_x_low_read_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.
