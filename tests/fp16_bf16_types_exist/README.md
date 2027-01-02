# FP16/BF16 type macros

CUDA 13.5's `<cuda_fp16.h>` and `<cuda_bf16.h>` define
`__CUDA_FP16_TYPES_EXIST__` and `__CUDA_BF16_TYPES_EXIST__` for C++ code, each
with an empty expansion. Code written for CUDA tests these macros to decide
whether the half and BF16 types are available, so without them its half/BF16
paths drop out silently.

`probe.cu` is unchanged CUDA source. It prints the macros seen by the host
pass and where the conversions run, the length of each macro's spelling (1 for
an empty expansion), and one conversion guarded by each macro: FP16 1.75 and
BF16 1.75. The other words remain `0xee` when their macro is absent.

`gb10.txt` is the output of `nvcc -std=c++17 -arch=sm_121a probe.cu` on an
NVIDIA GB10 (driver 580.196.07), using `/usr/local/cuda-13.5/bin/nvcc`. gpuq
job 2572 ran it twice with identical output; job 2574 repeated the comparison
and confirmed the GPU and driver. The capture SHA-256 is
`c58a8c35e264321cc855e82e3c4b083527d168825dfa935a5f71d1b1d060da4b`.

`fp16_bf16_types_exist` replays the build tree.
`fp16_bf16_types_exist_installed` replays a relocated installation, then
removes each macro from its installed header in turn. Each removal must clear
that macro's bit, spell its name, and turn exactly its own conversion into
`0xee`; restoring both headers must replay GB10 again.
