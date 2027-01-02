# Sparse coalesced-group synchronization

Each of 38 cases launches two warps with independently chosen sparse
masks. Cases include high lanes, holes, alternating masks, nearly full
warps and every singleton position in both warps. Inactive lanes write
no records. Each active lane selects its next and previous peers by
compact rank in the actual `coalesced_threads()` group.

Every lane writes its own distinct shared word, synchronizes with
`group.sync()`, then reads both peers' words. A second round uses a
different bank and `cooperative_groups::sync(group)`. Peer discovery
happens before either bank is written. Each bank has one writer per
element and remains read-only after its corresponding barrier. The
singleton case reads back the caller's own word. The fixture never
reads inactive lanes' shared slots.

The CPU-only fault returns a first-round word in place of one
second-round result. The checker must reject the exact stale field.
The fault leaves all synchronization intact and introduces no invalid
shared-memory accesses. The CUDA executable refuses the fault argument.

The CPU checker independently enumerates active ranks and peers from
the masks. Each run verifies 2,432 records of eight 32-bit words. Its
schedules are ascending, descending, seeded:17 and a seeded block
order with interleaved warps. At capture time, compare membership first:
CUDA coalescing reflects the lanes active at the call site. If hardware
forms a different valid group, verify its peer reads against its
observed membership before treating it as a synchronization mismatch.

## Run

From the repository root, reuse the normal build directory for each
configuration. Set `CACHE` to the shared compiler launcher and `NVCC`
to CUDA 13.5's compiler.

```bash
cmake --build "$build" --target cg_sparse_sync cooperative_groups_test
ctest --test-dir "$build" -R '^(cg_sparse_sync|cooperative_groups_gb10)$' -V
"$CACHE" "$NVCC" -std=c++17 -O3 -arch=sm_121a -x cu \
  -c tests/cooperative_groups/sparse_sync/fixture.cpp -o "$build/cg-sparse-sync-gb10.o"
"$NVCC" -arch=sm_121a "$build/cg-sparse-sync-gb10.o" -o "$build/cg-sparse-sync-gb10"
```

For the installed replay, configure this directory as a standalone
CMake project with `CMAKE_PREFIX_PATH` pointing at the relocated emulator
package. Build the consumer and run `ctest -R '^cg_sparse_sync$' -V`.
The same test checks the GB10 bytes, the stale-result control and the
altered capture control.

## GB10 results

CUDA 13.5.79 compiled and linked the same workload for `sm_121a`.
Spark A job 545 captured 2,432 records in one nonexclusive gate job
capped at two minutes. The records contain eight little-endian 32-bit
words per thread, in case and then thread order. GB10 formed the same
groups used by the CPU oracle in all 199 active lanes.

The 77,824-byte capture `sparse-sync-gb10.bin` has SHA-256
`48058e5c2f0c8948c3cd72e8e9eda6f60116f0de4cf6ccf843cc3fe45da5985f`.
CTest verifies the digest, independently checks every field, and
compares raw CPU output with the capture under all four schedules.
The CPU fault and an altered copy of the hardware record both reject
the stale word at case 0, thread 0. This fixture does not change
scheduler or emulator code.
