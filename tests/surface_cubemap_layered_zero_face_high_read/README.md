# Cubemap layered Zero-mode high-layer-face reads

Standalone installed-consumer fixture (`surface_cubemap_layered_zero_face_high_read_installed`) for `surfCubemapLayeredread` with `cudaBoundaryModeZero` past the last layer-face on a
`cudaSurfaceTypeCubemapLayered` surface of two layers of six 3 x 3 `uint32_t` faces (layer-face index 0 to 11). `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2434, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge cell (X = 4 B, Y = 1, layer-face 11) and the out-of-range coordinates (X = 4 B, Y = 1, layer-face 12), (X = 4 B, Y = 1, layer-face 13), (X = 4 B, Y = 1, layer-face 32767). Pointer-out and value-return reads return exactly `00000000`.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeZero` behaviour,
   then compares every emulator field with it.
3. **Controls:** The Clamp substitution matches GB10 and is rejected by the Zero expectation. A one-bit change in each compared result must fail the comparison. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_cubemap_layered_zero_face_high_read_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.
