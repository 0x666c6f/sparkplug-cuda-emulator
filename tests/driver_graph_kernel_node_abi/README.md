# Driver graph kernel parameter layout

The unchanged C11 and C++17 consumers compare sizes, alignments, member
offsets and initialized bytes with the CUDA 13.5 `cuda.h` host ABI on LP64
Spark A. Both SDK consumers produced the same 30 lines. The digest of
`cuda-13.5-lp64.txt` is
`4c503118b7ba183f13049dc65f511785af5818913d579d911a8048b838dca1f3`.

CTest rejects a same-size substitute for the kernel member's type and a
same-size swap of two dimension fields. The public union's total size and
existing member offsets are preserved. The check concerns the host ABI.
Graph creation, parameter updates and execution require separate behavior
fixtures.
