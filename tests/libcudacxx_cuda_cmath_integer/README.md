# `<cuda/cmath>` on whole numbers in a kernel, with the answers of a GB10

`integer.cu` calls `mul_hi`, `isqrt`, `ilog2`, `ceil_ilog2`, `ilog10`, `ipow`, `neg`, `uabs`, `ceil_div`, `round_up`, `round_down`, `is_power_of_two`, `next_power_of_two`, `prev_power_of_two`, and `/` and `%` of `fast_mod_div`, in a kernel, for the ten types of 8 to 128 bits: 160 cases of 16,384 inputs, 2,621,440 answers. The kernel makes the inputs (beside 0, the largest signed number, all ones, powers of two, and any bits), so `check.py --inputs IN` only names them, and the program refuses another name.

- **GB10:** gate 1899, CUDA 13.5, twice the same, every bit: `gb10.txt` holds the SHA-256 of each case. This source, which takes `IN OUT`, gave the same 160 digests in gates 3898 and 3899, and refuses an IN that does not name these inputs.
- **Python:** each answer is also computed from whole numbers with no width. Ten cases are not the exact numbers, on the GB10 too: CUDA's own `ipow` gives 0 where the answer is exactly the top bit (`cuda::ipow(2u, 31) == 0`). For a power of two as the base, `ipow.h` asks `shift >= countl_zero(base)` where `>` is right. The emulator gives CUDA's answer, and `gb10.txt` is the reference. `check.py OUT -v` lists them.
- `mul_hi` is the one with device code of its own: `__mulhi`, `__umulhi`, `__mul64hi` and `__umul64hi`.
- **Control:** `-DFAULT_LOW_HALF` gives the low half of the product. The ten cases of `mul_hi` miss, and no other.
- Not here: two different types, enums, and the inputs that the functions exclude.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a integer.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT`.

CTest: `libcudacxx_cuda_cmath_integer_replay` holds the answers to gb10.txt, `libcudacxx_cuda_cmath_integer_faults` builds the program with -DFAULT_LOW_HALF and requires that it misses them, and `libcudacxx_cuda_cmath_integer_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
