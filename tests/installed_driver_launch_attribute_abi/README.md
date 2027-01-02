# Installed Driver launch attribute ABI fixture

This standalone, CPU-only check builds and installs the emulator into a temporary prefix, moves that prefix, and removes the temporary source and build directories. It then compiles and runs consumers against the relocated install and against local CUDA 13.5 headers.

Run from the repository root:

```sh
python3 -IB tests/installed_driver_launch_attribute_abi/check.py NEW_DIRECTORY [CC] [CXX] [CUDA_INCLUDE]
```

`NEW_DIRECTORY` must not exist. `CC` and `CXX` default to `gcc` and `g++` (or the corresponding environment variables). `CUDA_INCLUDE` defaults to the first local CUDA 13.5 include directory; an explicit directory must contain CUDA 13.5 `cuda.h` and `cuda_runtime_api.h`.

The matrix covers C11 and C++17 consumers, with `cuda.h` before `cuda_runtime_api.h` and in the reverse order. Each positive probe prints size, alignment, and representative field offsets for `CUlaunchAttributeValue`, `CUlaunchAttribute`, and `CUlaunchConfig`. The installed and CUDA reports must match byte-for-byte for every language and include order. Only fields declared by both header sets are used; newer CUDA-only attribute members are not part of this ABI comparison.

The negative probe deliberately asserts that `CUlaunchAttribute.value` starts at `sizeof(CUlaunchAttribute) + 1`, which is impossible for a valid object layout. Every language, include order, and header set must reject it with `wrong_attribute_offset`. Logs, include traces, ABI reports, and a machine-readable summary are written below `NEW_DIRECTORY`.
