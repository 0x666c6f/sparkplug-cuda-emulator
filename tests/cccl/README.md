# CUB and Thrust

[docs/CCCL.md](../../docs/CCCL.md) says how a program with them is built, and `check.py` does the same. CTest runs it with the CUB and Thrust of `tests/cccl_headers/cccl-3.5.0.tar.xz` (the files of CUDA 13.5), so also in hosted CI, or with the `include/cccl` of a toolkit that `CUDA_EMULATOR_LIBCUDACXX` names.

| Part | What it holds |
|---|---|
| `replay` | [algorithms.cu](algorithms.cu) and [blocks.h](blocks.h) in 13 programs: 617 lines of 47 kinds of case, those of the algorithms with 0, 1, 37, 4,096 and 70,001 elements of up to six types. The digest of all output of each is that of a GB10 |
| `faults` | Three changes of the emulator that must show: one processor with one block at a time as the answer to CUB, a predicate that is turned around, and a shuffle that misses the last thread |
| `stops` | A scan with the blocks in another order, and two wrong ways to build |

One GB10 (`sm_121a`, CUDA 13.5) gave [gb10.txt](gb10.txt) on 30 December 2026, twice the same. From this folder:

```sh
mkdir -p gb10
for part in 0 1 2 3 4 5 6 7 8 9 10 11 12; do
  nvcc -O3 -std=c++17 -I/usr/local/cuda-13.5/include/cccl -gencode arch=compute_121a,code=sm_121a -DCCCL_PART=$part algorithms.cu -o algorithms && ./algorithms > gb10/$part
done
python3 -IB check.py digests gb10
```

Scans of `float` are not among the cases. With 100,000 elements and more a GB10 gave other last bits from one run to the next.
