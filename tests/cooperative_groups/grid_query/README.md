# Installed grid metadata replay

The standalone consumer uses the installed emulator through the exported
`cuda_emulator::cuda_emulator` target. The in-tree build registers the same
replay when `BUILD_TESTING` is enabled. Both use the emulator's
`cooperative_groups::grid_group` from `<cooperative_groups.h>`, the same
header the CUDA build includes.

Four grid shapes exercise X, Y and Z. Blocks have 32, 64 or 96 threads
along X. This simulator revision requires whole X warps with unit Y and Z
block dimensions. The oracle enumerates coordinates and derives
block-major ranks independently of the header and the record write address.
It checks every field for all 2,208 threads. Two separate controls set
ordinary validity to true and interleave block ranks inside local thread
ranks. Each must fail on the intended field.

## GB10 results and API availability

CUDA 13.5.79 compiled the fixture for `sm_121a`. Spark A captured all
four ordinary launches on GB10 in one non-exclusive dev job (325).
The file holds 2,208 records of 21 little-endian 64-bit words. Its
370,944 bytes matched Debug and Release replay across ascending,
descending and seeded:17. Both fault controls were caught in every run.

- **Available and compared.** Every `is_valid()` flag was false.
  Static queries for size, dimensions, coordinates and linear ranks
  matched on every thread. The CUDA 13.5 static implementations read
  launch geometry and do not load a cooperative workspace.
- **Unavailable on ordinary launches.** Grid synchronization and its
  split barrier require a cooperative launch. The fixture never calls
  them. No positive cooperative validity is claimed.
- **Outside the capture.** Cluster queries and multidimensional thread
  blocks are outside this fixture. No captured field had an undefined
  value under the tested ordinary launch conditions.

See NVIDIA's [Grid Group documentation](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#grid-group-cg).

## Run

Install the candidate into an empty prefix. Set `emulator` to this checkout, `build` to an existing emulator build
directory for Debug or Release, `mode` to the corresponding build type,
`CACHE` to the shared compiler launcher and `SCCACHE_DIR` to the shared
cache directory. Run from this fixture directory. Use GNU C++17,
CMake 3.16+ and Python 3.8+.

```bash
set -e
ulimit -c 0
export SCCACHE_CACHE_SIZE=20G
cmake -S "$emulator" -B "$build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_C_COMPILER_LAUNCHER="$CACHE" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE" \
  -DCMAKE_CUDA_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build" --target cuda_emulator_sim cuda_emulator_races -j2
cmake --install "$build" --prefix "$prefix"
python3 -IB "$emulator/tools/check_core.py" --package "$prefix"
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE"
cmake --build "$consumer_build" -j2
ctest --test-dir "$consumer_build" -V --no-tests=error
```

Set `consumer_build` to a fresh directory, separate from the emulator
build. Both clean consumers matched all 370,944 bytes across three
schedules and rejected the wrong-rank and false-validity controls.
