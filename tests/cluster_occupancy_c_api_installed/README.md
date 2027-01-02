# cluster_occupancy_c_api_installed: the two cluster occupancy queries by their C declarations, against a GB10

`queries.c` is C11. It includes only `cuda_runtime_api.h` and `stdio.h`/`string.h`, fills in `cudaLaunchConfig_t` and
`cudaLaunchAttribute` as C structures, and calls `cudaOccupancyMaxPotentialClusterSize` and
`cudaOccupancyMaxActiveClusters` with each kernel as `const void *`. `kernels.cu` has the kernels of
tests/cluster_occupancy_runtime/check.cpp, sets the same attributes and gives their addresses (and the last error) to C.
The program prints the lines of check.cpp that have a cluster attribute or a `__cluster_dims__` kernel: the opt-in
line, the 320 sweep records of 16 shapes, the 52 geometry cases and the 7 fixed-kernel cases.

`gb10.txt` is the output of GB10 gate jobs 2769 and 2774 (CUDA 13.5, driver 580; two runs each, the same bytes) for
these two sources, built with nvcc for sm_121a; job 2767, where `queries.c` called `cudaGetLastError` itself, gave the
same bytes. Its 380 lines are also the matching lines of GB10 gate 2367 of tests/cluster_occupancy_runtime, in order.

`installed.py` installs the build, moves the package, builds the two sources against it with CMake (C11 with
`-Werror=implicit-function-declaration`), and requires the 380 lines to equal both records. Two controls: one active
count of the golden changed by 4 has to be found on its line only, and the same `queries.c` with the two names
renamed away from their declarations has to fail to compile.
