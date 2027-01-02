# Installed cudaFuncGetParamCount

`probe.cpp` is the unchanged probe of Spark A GPU gate 1327 (CUDA 13.5, driver 580.196.07, GB10), built with `nvcc -x cu -std=c++17 -arch=sm_121a` for both default-stream modes.
It loads a PTX 8.8 library with a kernel of no parameters and one of three, and asks each for its parameter count. Both modes gave `gb10.txt`
(SHA-256 `2f9cdc6697543ce6089734312813b9bee9ac9095099cbac219bb5c58195f499d`): `cudaErrorCallRequiresNewerDriver` (36) for both, with the count still at its sentinel 999 and both guards intact.
CUDA 13.5's runtime needs a newer driver for this call than the 13.0 driver of Spark A. That is the driver version the emulator reports (`cudaDriverGetVersion` 13000), so it answers the same way.

`installed.sh BUILD CONFIG` builds the same probe against the relocated installed package in both modes and compares it with `gb10.txt`. As a control, the answer of a newer driver (status 0, counts 0 and 3) must not pass.
Run with `CUDA_EMULATOR_FIXTURES=ON`: `ctest -R '^runtime_func_get_param_count_installed$'`.
