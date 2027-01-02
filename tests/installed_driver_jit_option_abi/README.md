# Installed Driver JIT option ABI fixture

This standalone, CPU-only check builds and installs the emulator into a temporary prefix, moves that prefix, and removes the temporary source and build directories. It then compiles and runs consumers against the relocated install and against local CUDA 13.5 headers.

Run from the repository root:

```sh
python3 -IB tests/installed_driver_jit_option_abi/check.py NEW_DIRECTORY [CC] [CXX] [CUDA_INCLUDE]
```

`NEW_DIRECTORY` must not exist. `CC` and `CXX` default to `gcc` and `g++` (or the corresponding environment variables). `CUDA_INCLUDE` defaults to the first local CUDA 13.5 include directory; an explicit directory must contain CUDA 13.5 `cuda.h` and `cuda_runtime_api.h`.

The matrix covers C11 and C++17 consumers, with `cuda.h` before `cuda_runtime_api.h` and in the reverse order. Each positive probe checks all `CUjit_option` values from `CU_JIT_MAX_REGISTERS` through `CU_JIT_NUM_OPTIONS`, and checks the exact function-pointer types of `cuModuleLoadDataEx` and `cuLinkCreate` against the CUDA 13.5 declarations. The signature checks are compile-time only; the executables only print enum values and never call a driver function. Installed and CUDA reports must match byte-for-byte for every language and include order.

Each negative probe deliberately adds a parameter to the expected `cuModuleLoadDataEx` function-pointer type and asserts the wrong value for `CU_JIT_MAX_REGISTERS`. Every language, include order, and header set must reject both controls with `negative_control_signature` and `negative_control_enum`. Logs, include traces, ABI reports, and a machine-readable summary are written below `NEW_DIRECTORY`.
