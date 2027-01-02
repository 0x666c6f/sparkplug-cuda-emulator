# libcu++ limits and classification of the small-float classes

With CCCL's FP16 and BF16 support on (#1320), libcu++ 3.5 specializes
`cuda::std::numeric_limits` and the classification functions for CUDA's
`__nv_fp8_e4m3`, `__nv_fp8_e5m2`, `__nv_fp8_e8m0`, `__nv_fp6_e2m3`,
`__nv_fp6_e3m2` and `__nv_fp4_e2m1`. This test pins those answers to GB10.

`gb10.cu` is the unchanged probe of GB10 gpuq gate 2251 (CUDA 13.5,
`-arch=sm_121a`). For each type it gave `max`, `min`, `lowest`, `epsilon`,
`infinity`, `quiet_NaN` and `denorm_min`, and for every storage value one byte:
`isnan | isinf << 1 | isfinite << 2 | isnormal << 3 | signbit << 4 |
fpclassify << 5`. `gb10.txt` holds those bytes (6 lines). The same probe built
on the CPU with the toolkit's headers gives the same bytes.

`check.cpp` prints the same bytes with the emulator's headers. `check.py`
builds it as Debug and Release and requires every type to be specialized and
equal to GB10. `libcudacxx_small_float_installed` does the same with the
headers of the installed package after it has been moved.

Controls, each refused by exactly the types it takes away:
`CCCL_DISABLE_NVFP8_SUPPORT` (all six, since FP6 and FP4 build on FP8),
`CCCL_DISABLE_NVFP6_SUPPORT` (the FP6 and FP4 types) and
`CCCL_DISABLE_NVFP4_SUPPORT` (E2M1). With the limits alone, those types become
unspecialized with zero bytes and the others stay equal to GB10. With
classification, the build stops. A flipped bit of one GB10 byte is refused too.
