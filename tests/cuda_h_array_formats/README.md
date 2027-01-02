# cuda_h_array_formats

`<cuda.h>` declares only CUDA 13.5 `CUarray_format` values, under CUDA's names.
CUDA 13.5 has no `CU_AD_FORMAT_BFLOAT16` (only `CU_TENSOR_MAP_DATA_TYPE_BFLOAT16`, a tensor map type), so the
emulator no longer declares `CU_AD_FORMAT_BFLOAT16 = 0xe0`.

- `cuda135.txt`: the 66 `CUarray_format` names and values of `/usr/local/cuda-13.5/include/cuda.h`.
- `gb10.txt`: a GB10 (driver 580.196.07) refuses the raw values 0xe0, 0xdf, 0xe1, 0xcc, 0xff and 7 in
  `cuArrayCreate` and `cuArray3DCreate` with `CUDA_ERROR_INVALID_VALUE` (1) and makes no array, with 1 or 4 channels.
  It makes arrays for 0x01, 0x20, `UNORM_INT8X1` with 1 channel and `SNORM_INT16X4` with 4 channels, and refuses
  `UNORM_INT8X1` with 4 channels and `SNORM_INT16X4` with 1 channel. Made by `probe.cpp` (nvcc 13.5), two identical
  runs. The driver array calls belong to Emu Texture; this test only checks that the capture holds the refusal of
  0xe0 that their calls have to replay.
- `check.py`: installs the build at a relocated path and checks every declared value against `cuda135.txt`,
  with a static assertion per value, that a consumer naming `CU_AD_FORMAT_BFLOAT16` does not compile, and four
  wrong headers plus the restored name as controls.

The other CUDA 13.5 formats (compressed, YUV, packed and planar, `CU_AD_FORMAT_MAX`) are not declared yet; the
check reports how many.
