# 2D layered Clamp-mode negative-layer reads

Standalone installed-consumer fixture (`surface_2d_layered_clamp_layer_low_read_installed`) for `surf2DLayeredread` with `cudaBoundaryModeClamp` below the first layer on a
`cudaSurfaceType2DLayered` surface of 4 x 3 `uint32_t` words by 3 layers. `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2408, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge cell (X = 4 B, Y = 1, layer 0) and the out-of-range coordinates (X = 4 B, Y = 1, layer -1), (X = 4 B, Y = 1, layer -2), (X = 4 B, Y = 1, layer -32768). Pointer-out and value-return reads return the edge word. GB10 wraps the layer index to 16 bits before applying the boundary mode, so these negative layers are out of range above the last layer and Clamp selects the last layer.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeClamp` behaviour,
   then compares every emulator field with it.
3. **Controls:** The Zero substitution matches GB10 and is rejected by the Clamp expectation. A one-bit change in each compared result must fail the comparison. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_clamp_layer_low_read_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.
