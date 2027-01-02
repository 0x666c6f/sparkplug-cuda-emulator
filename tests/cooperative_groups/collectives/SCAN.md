# Cooperative group reductions and scans

The block and tile support from #205 is required. The public headers are
`<cooperative_groups/reduce.h>` and `<cooperative_groups/scan.h>`.
Both use a shared private header. The simulator archive contains the
binary64 addition helper, so the installed consumer needs only
`cuda_emulator::cuda_emulator`.

## Compile checks

Run from the repository root with a built simulator in `$build`, a shared
compiler launcher in `$CACHE` and CUDA 13.5 nvcc in `$NVCC`. No GPU is used.

```bash
n=tests/cooperative_groups/collectives
python3 "$n/check_scan_types.py" "$build" --launcher "$CACHE" --nvcc "$NVCC"
python3 "$n/check_scan_types.py" "$build" --launcher "$CACHE"
```

The same 57 translation units exercise the implementation and compare the
declared return type with the callable result. The driver requires specific
diagnostics for the 29 rejected cases. Seven of the 28 accepted cases trigger
a CUDA warning about a reference to a local variable. They compile in the
emulator, which stops with a diagnostic if executed. Never run these cases
on hardware.

## GB10 results

The same kernel in `fp64_values.cpp` ran on Spark A with CUDA 13.5.79
(`-O3 -std=c++17 -arch=sm_121a`) and in the emulator. One non-exclusive
job captured the 24 × 24 ordered pairs. Each of the 576 blocks processes
one pair. Every lane in the 32-thread block writes the results of its
two-thread tile. Lanes 2 and 31 also write a coalesced group result.
Each row stores nine binary64 words, in this order.

1. Sum reduction
2. Inclusive and exclusive sums with the default operator
3. Inclusive and exclusive sums with explicit double addition
4. Minimum reduction
5. Custom maximum reduction, inclusive scan and exclusive scan

The input includes signed zeros, subnormals, halfway cases, infinities,
overflow and signed quiet and signaling NaNs. Recreate the input and
check the two SHA-256 digests with the following commands.

```bash
python3 -IB "$n/check_fp64.py" --inputs > "$build/fp64-input.bin"
sha256sum "$build/fp64-input.bin" "$n/fp64-gb10.bin"
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| fp64-input.bin | 9,216 | eb393014be46c4f2ade66df23b3e02556bd0549b65fa804ef1ecffabbbed9686 |
| fp64-gb10.bin | 1,410,048 | ff644db8bbbce7448c780e77294d96cf96604b7329cc19fd5ca80ad1364e7378 |

## Replay and installed consumer

Set `build` to an existing build directory for the chosen configuration,
`mode` to Debug or Release, `CACHE` to the shared compiler launcher and
`SCCACHE_DIR` to the shared cache. Use an empty installation prefix.

```bash
set -e
ulimit -c 0
export SCCACHE_CACHE_SIZE=20G
n=tests/cooperative_groups/collectives
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_C_COMPILER_LAUNCHER="$CACHE" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE" \
  -DCMAKE_CUDA_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build" --target cuda_emulator_sim cuda_emulator_races \
  cg_fp64_replay cg_scan_replay cg_reduce_probe11_replay cooperative_groups_test -j2
ctest --test-dir "$build" -R '^(cg_(fp64|scan|reduce_probe11)_replay|cooperative_groups_gb10)$' -V
cmake --install "$build" --prefix "$prefix"
python3 -IB tools/check_core.py --package "$prefix"
cmake -S "$n/consumer" -B "$build/consumer" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build/consumer" -j2
ctest --test-dir "$build/consumer" --output-on-failure
```

All three captures are registered by default when `BUILD_TESTING` is enabled.
The FP64 pair sweep checks a rational addition oracle, byte-for-byte replay
and a flipped NaN payload in a sparse inclusive scan. The integer and FP32
sweep checks independent integer results and rejects a damaged inclusive scan.
The probe 11 reduction sweep checks the raw capture and rejects a flipped
FP64 zero sign. See [the probe 11 notes](REDUCE-PROBE11.md) for its coverage.

The installed consumer includes each public header as the first include in a
separate translation unit. It checks every lane of a four-thread tile by
running binary64 reduction and both scans through the exported CMake target.

To run the three original capture checkers against a relocated package,
configure this directory as a standalone CMake project. Set
`CMAKE_PREFIX_PATH` to the relocated prefix, build the consumer, and
run CTest. This keeps the original test registrations, oracle checks,
and per-capture fault controls. The `consumer/` project still provides
the separate first-include and public-header smoke test.
