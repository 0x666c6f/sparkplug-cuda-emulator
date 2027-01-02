# Sparse Cooperative Groups partition fixture

CUDA 13.5.79 exposes `binary_partition(group, bool)` and
`labeled_partition(group, label)` through `<cooperative_groups.h>`.
Both return `coalesced_group` for a coalesced parent or a static tile
of at most 32 threads. CUDA 13.5.79 compiled typed and size-erased
32-thread tiles for `sm_121a`. Compile probes rejected a thread block
parent, a generic `thread_group` parent, 64-thread static tiles, and
floating-point labels. The label overload accepts integral and pointer
types. These public forms are already present in the emulator.

Binary partitions assign subgroup ranks in false-then-true order when
both predicates exist. An all-false or all-true parent produces one
subgroup at rank zero. Boolean labels give the same result. Other labels
order subgroups by the first participating lane in each subgroup.
Within each subgroup, member ranks follow increasing physical lane.

The previous group replay already sampled sparse partition results,
including selected shuffle, ballot, and meta-rank or meta-size fields.
This fixture checks each returned subgroup's complete size and rank
metadata and reads its first and last members to verify membership.
The representative label is read from the subgroup leader.

The 38 two-warp cases cover interleaved predicates, irregular sparse
masks, all-true and all-false masks, and every singleton lane position
in each warp. Each active lane performs five partitions, then repeats
them inside a four-member chunk of the sparse parent. Labels include
bool, negative signed integers, unsigned 64-bit values with identical
low bits, and pointers. The fixture records pointer-equivalence tokens,
so it does not depend on host and device addresses matching.

The independent oracle covers all 2,432 rows, including inactive lanes.
The wrong-subgroup control flips the predicate at case 0, thread 0
before calling the actual binary partition overload. The verifier
must reject the resulting subgroup size at that row.

## Run

From the repository root, reuse the normal build directory for each
configuration. The default CTest registers the CPU fixture.

```bash
cmake --build "$build" --target cg_sparse_partition cooperative_groups_test
ctest --test-dir "$build" -R '^(cg_sparse_partition|cooperative_groups_gb10)$' -V
```

To run the same checker against an installed package, point
`CMAKE_PREFIX_PATH` at its installation prefix.

```bash
cmake -S tests/cooperative_groups/sparse_partition -B "$consumer_build" \
  -DCMAKE_PREFIX_PATH="$installed_prefix"
cmake --build "$consumer_build" --target cg_sparse_partition
ctest --test-dir "$consumer_build" -R '^cg_sparse_partition$' -V
```

## GB10 results

Spark A job 521 captured all 2,432 records in one nonexclusive gate
job capped at two minutes. CUDA 13.5.79 compiled the same source
for `sm_121a`. Each row has 70 little-endian 32-bit words. Tokens
record pointer equality and exclude the actual pointer addresses.
The 680,960-byte capture matched the frozen CPU output byte for byte.
There were no alternate subgroup choices in this capture.

CTest checks the independent oracle and the capture digest, including
the inactive records. Debug and Release replay the capture across
ascending, descending, seeded and mixed interleaved orders. The
wrong-subgroup control still fails at case 0, thread 0.

Capture SHA-256:
`2e09d14113ed805d9f44f1299d835fa5742a88547b4d0709e57b65feed257b43`.

The compiler acceptance matrix is in [cuda-13.5-matrix.tsv](cuda-13.5-matrix.tsv).
Reproduce it with `python3 -IB measure_cuda.py --launcher "$CACHE"` from
this directory, with `CACHE` set to the shared compiler launcher.
