# libcu++ bit_cast, fabs, abs and copysign of the small-float classes

libcu++ 3.5 gives `cuda::std::bit_cast`, `fabs`, `abs` and `copysign` for CUDA's `__nv_fp8_e4m3`, `__nv_fp8_e5m2`, `__nv_fp8_e8m0`,
`__nv_fp6_e2m3`, `__nv_fp6_e3m2` and `__nv_fp4_e2m1`. (`fmax` and `fmin` do not compile for them with CUDA's headers either.)

`gb10.cu` is unchanged CUDA source. For each type it prints `bit_cast<unsigned char>`, `fabs` and `abs` of every storage value, and
`copysign(v, s)` for every pair of values. It ran on GB10 (gpuq job 2524, `nvcc -std=c++17 -arch=sm_121a -O3`, two identical runs);
`gb10.json` keeps the SHA-256 of each type's bytes. The same source built on the CPU with the toolkit's headers gives the same bytes.

`libcudacxx_small_float_cmath` builds `gb10.cu` as C++ with the emulator's headers in Debug and Release and requires every type to equal
GB10. `libcudacxx_small_float_cmath_installed` does the same with the headers of the installed package after it has been moved.
Controls: each of `CCCL_DISABLE_NVFP8_SUPPORT`, `CCCL_DISABLE_NVFP6_SUPPORT` and `CCCL_DISABLE_NVFP4_SUPPORT` must stop the build, and one
changed bit in the answers of each type must be refused for that type alone.
