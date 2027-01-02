# `cuda::std::exp2` and `log10` of `__half` and `__nv_bfloat16` in a kernel, with the answers of a GB10

`half_exp2_log10.cu` takes `cuda::std::exp2` and `cuda::std::log10` in a kernel of every bit pattern of `__half` and of `__nv_bfloat16` (4 x 65,536 answers). libcu++ chooses between `::hexp2`/`::hlog10` for device code and a detour through `float` for the host with `NV_IF_ELSE_TARGET`; behind nvcc.h and cccl.h a kernel asks that at run time and gets the device branch, the host keeps its own.

- **GB10:** gate 2757, twice the same, every bit; the emulator has the same bits with its Debug and its Release library. **Python:** each answer is the exact value rounded to the format or one of its neighbours (CUDA's 1 ulp), with NaN, infinities and zeros where the functions have them.
- **Needs:** CCCL's half support behind cccl.h (EMU-CCCL-SMALL-FLOAT-01). Without cccl.h, libcu++ is compiled as host code and takes its host branch everywhere, as docs/CCCL.md says (EMU-LCX-HALF-EXP2-LOG10-HOST-BRANCH-01).
- **Control:** `-DFAULT_HOST_BRANCH` computes what the host branch does, through `float`, and misses: on a GB10 that differs for 4 patterns of `__half`.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a half_exp2_log10.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `cccl_half_exp2_log10_replay` holds the answers to gb10.txt, `cccl_half_exp2_log10_faults` builds the program with each of -DFAULT_HOST_BRANCH and requires that each misses them,
and `cccl_half_exp2_log10_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
