# The overflow functions of `<cuda/numeric>` in a kernel, with the answers of a GB10

`numeric.cu` calls, in a kernel, `cuda::add_overflow`, `sub_overflow`, `mul_overflow`, `div_overflow`, `saturating_add_overflow`, `saturating_sub_overflow`, `saturating_mul_overflow` and `saturating_div_overflow` for the ten types of 8 to 128 bits. It also calls `add`, `sub`, `mul`, `div`, `cast` and `saturating_cast` forms for six mixed triples of result and operand types. That is 116 cases of 16,384 inputs and 1,900,544 answers, each with the value and whether it overflowed. The kernel makes the inputs, so `check.py --inputs IN` only names them, and the program refuses another name.

- **GB10:** gate 1837, CUDA 13.5, twice the same, every bit: `gb10.txt` holds the SHA-256 of each case. This source, which takes `IN OUT`, gave the same 116 digests in gates 3934 and 3935, and in gate 3936 refused an IN with another name.
- For unsigned numbers of 32, 64 and 128 bits the device code is `add.cc` and `addc.u32 %1, 0, 0` (`subc` for subtraction), the PTX carry forms of `tools/inline_ptx.py`.
- **Python:** each answer is also computed from whole numbers with no width. In six mixed cases CUDA's own answers are not the exact ones, on the GB10 too (for example `add_overflow<int8_t>(uint64_t, int8_t)`, where a common type wraps). The emulator gives CUDA's answers, and `gb10.txt` is the reference.
- **Control `-DFAULT_LOST_CARRY`** drops the carry between the halves of 128 bits: exactly `add_overflow u128` misses, 7,042 answers.
- Not here: `isclose`, `narrow` and `narrow_cast`.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a numeric.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT`.

CTest: `libcudacxx_cuda_overflow_replay` holds the answers to gb10.txt, `libcudacxx_cuda_overflow_faults` builds the program with -DFAULT_LOST_CARRY and requires that it misses them, and `libcudacxx_cuda_overflow_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
