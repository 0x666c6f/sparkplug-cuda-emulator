# Cubemap layered Trap-mode negative-layer-face reads

Standalone installed-consumer fixture (`surface_cubemap_layered_trap_face_low_read_installed`) for `surfCubemapLayeredread` with `cudaBoundaryModeTrap` below the first layer-face on a
`cudaSurfaceTypeCubemapLayered` surface of two layers of six 3 x 3 `uint32_t` faces (layer-face index 0 to 11). `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2434, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge cell (X = 4 B, Y = 1, layer-face 0) and the out-of-range coordinates (X = 4 B, Y = 1, layer-face -1), (X = 4 B, Y = 1, layer-face -2), (X = 4 B, Y = 1, layer-face -32768). Each pointer-out and value-return read runs alone and must trap: error 700 on GB10, the emulator's `surface boundary trap` abort. GB10 wraps the layer-face index to 16 bits before applying the boundary mode, so these negative indices are out of range above the last layer-face and Clamp selects the last layer-face.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeTrap` behaviour,
   then compares every emulator field with it.
3. **Controls:** Zero and Clamp substitutions at the same coordinates do not trap, match GB10 and are rejected by the Trap expectation. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_cubemap_layered_trap_face_low_read_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.
