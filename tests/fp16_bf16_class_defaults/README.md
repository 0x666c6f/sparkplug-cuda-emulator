# The FP16 and BF16 class members that no other test reads

`probe.cu` checks six members of CUDA's classes, with the same source that nvcc ran on a GB10:
- the four default constructors `__half()`, `__half2()`, `__nv_bfloat16()` and `__nv_bfloat162()`, as `T{}`, which CUDA value-initializes to +0;
- `__half::operator=(const volatile __half_raw &) volatile` and `__nv_bfloat16::operator=(const volatile __nv_bfloat16_raw &) volatile`, for every one of the 65,536 codes, read back through `operator T##_raw() const volatile`.

The device memory is filled with 0xA5 first, so a value-initialization that writes nothing would show.

| Test | What it runs |
|---|---|
| `fp16_bf16_class_defaults` | the probe as this build makes it |
| `fp16_bf16_class_defaults_installed` | the probe built from the installed package alone, moved to another place, then two faults put into the installed `fp16_class.h`, each of which must be refused: the volatile assignment drops the lowest bit, and the default constructor gives a word that is not 0 |

**`gb10.txt`** is the output of `nvcc -std=c++17 -O3 -arch=sm_121a probe.cu` (CUDA 13.5.79) on a GB10 with driver 580.196.07, two runs with equal bytes. Both tests require the emulator's output to be these bytes.
