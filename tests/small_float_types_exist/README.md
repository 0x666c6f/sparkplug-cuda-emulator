# Small-float type macros

CUDA 13.5's `<cuda_fp8.h>`, `<cuda_fp6.h>` and `<cuda_fp4.h>` define
`__CUDA_FP8_TYPES_EXIST__`, `__CUDA_FP6_TYPES_EXIST__` and
`__CUDA_FP4_TYPES_EXIST__` for C++ code, each with an empty expansion. Code
written for CUDA tests these macros to decide whether the small-float types are
available, so without them its FP8, FP6 and FP4 paths drop out silently. As in
CUDA, `<cuda_fp4.h>` also brings the FP6 and FP8 macros and `<cuda_fp6.h>` the
FP8 macro.

`probe.cu` is unchanged CUDA source. It prints the macros seen by the host
pass, the macros seen where the conversions run, the length of each macro's
spelling (1 for an empty expansion), and nine conversions that run only when
their macro is defined (`0xee` otherwise): E4M3 1.75, E5M2 -3.5, E8M0 0.75,
UE5M3 3.0, E2M3 -1.25, E3M2 5.0, E2M1 -6.0 and 2.5, and packed E2M1
{0.25, -0.75}.

`gb10.txt` is the output of `nvcc -std=c++17 -arch=sm_121a probe.cu` on GB10
(driver 580.196.07), run twice with identical output. It equals CUDA 13.5's
host build of the same source with g++.

`small_float_types_exist` replays the build tree. `small_float_types_exist_installed`
replays a relocated installation, then removes each macro from its installed
header in turn. Each removal must clear that macro's bit, spell its name and
turn exactly its own conversions into `0xee`.
