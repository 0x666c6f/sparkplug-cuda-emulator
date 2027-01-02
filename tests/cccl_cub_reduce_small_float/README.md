# CUB's reductions of `__half` and `__nv_bfloat16` in the emulator, with the answers of a GB10

`cub_reduce.cu` runs `cub::DeviceReduce::Sum`, `Max` and `Min` of `__half` and of `__nv_bfloat16` for 11 lengths from 1 to 65,537 (odd and even ones, so that CUB's pairs of two and the last single element both occur). The inputs are in [-1, 1], with negative zeros.

- **Emulator change:** CUB's `thread_simd.cuh` calls `simd_operation_is_not_supported_before_sm53` and `_sm80` where a device is older than that. They are declared and never defined: nvcc drops those branches for an sm_121. In one pass both branches stay, so the program did not link. emu/cccl.h now makes these declarations definitions that stop with their name, as it already does for libcu++'s own (EMU-LCX-NV-TARGET-LINK-01). No kernel on a GB10 gets there.
- **GB10:** gate 2661, twice the same, every bit. **Python:** Max and Min are the largest and smallest input, and Sum is within the rounding bound of the exact sum.
- **Needs CUB:** registered only when `CUDA_EMULATOR_LIBCUDACXX` has `cub/cub.cuh`, as tests/cccl. It also needs CCCL's half support behind cccl.h (EMU-CCCL-SMALL-FLOAT-01).
- **Control:** `-DFAULT_SHORT` reduces one element fewer, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a cub_reduce.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `cccl_cub_reduce_small_float_replay` holds the answers to gb10.txt, `cccl_cub_reduce_small_float_faults` builds the program with each of -DFAULT_SHORT and requires that each misses them,
and `cccl_cub_reduce_small_float_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++ with CUB: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON` once the archive in tests/cccl_headers has CUB.
