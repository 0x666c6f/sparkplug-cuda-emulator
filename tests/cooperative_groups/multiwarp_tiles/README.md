# Multi-warp tile API probe

`measure_cuda.py` compiles the public CUDA 13.5.79 headers for
`sm_121a`. It checks the matrix without running any GPU code.

| Form | CUDA 13.5.79 compile result |
| --- | --- |
| Static width from a thread block | 64, 128, 256, 512 and 1,024 accepted. 33, 96 and 2,048 rejected. |
| Explicit shared scratch | `block_tile_memory<1024>` and `this_thread_block(scratch)` accepted for width 64, including with user-provided scratch required. |
| Nested static tile | 128 to 64 accepted. Equal and larger children rejected. |
| Conversion | Typed tile to `thread_block_tile<N>` accepted. Conversion to generic `thread_group` rejected. |
| Runtime width argument | Call compiles. The CUDA header rejects widths greater than 32 when the call executes. |
| Coalesced parent | Static width 64 rejected. |

The operation bundle compiles at all five accepted static widths. It
instantiates metadata, `sync`, `shfl`, `any`, `all`, `reduce`, `inclusive_scan`,
`exclusive_scan`, both invoke forms, and async copy with `wait` and
`wait_prior`. The probe uses an eight-byte value. Sixteen-byte values
are rejected for shuffle, reduce, scan and invoke broadcast. Ballot,
match and the up, down and XOR shuffles are missing from the multi-warp
tile type.

The diagnostic for an invalid multi-warp width lists only 64, 128,
256 and 512. The 1,024-thread form compiled, but the compile result
does not establish valid launch geometry, synchronization or execution
on GB10. CUDA's header requires static tiles to evenly divide their
parent and describes a larger parent as required. The fixture therefore
uses larger, divisible parents throughout.

## Simulator candidate

The public static partition overload supports metadata for 64- and
128-thread tiles from a thread block and for a 64-thread tile nested in
a 128-thread parent. Sized type erasure preserves size and both ranks.
These multi-warp tiles have no conversion to generic `thread_group`.
The candidate requires a strictly larger parent evenly divisible by its
tile width. Other multi-warp sizes and nested forms receive compile-time
diagnostics.

`cg_multiwarp_tile_metadata` calls the public API and compares 1,280
thread records in ascending, descending and seeded:17 orders.
It also checks rank and validity of the partition shape through
injected rank, ragged-parent, equal-parent and runtime-width controls.
A cross-warp `shfl` from a rank outside the tile stops with a diagnostic; `sync`, `shfl`,
`any` and `all` themselves are replayed against GB10 in `multiwarp_collectives`.
The existing partition, reduce, scan and invoke entry points reject
multi-warp tiles at compile time.
The candidate does not add the explicit scratch overload, cross-warp
free-function collectives or any new scheduler primitive.

## GB10 capture

Spark A job 449 captured all 1,280 rows in one nonexclusive gate job,
using `capture.cu` compiled with CUDA 13.5.79 for `sm_121a`. Each row
holds three tile records in direct-64, direct-128 and nested-64 order.
Each tile record has four little-endian 32-bit words for size, thread
rank, meta-group rank and meta-group size. The input geometry is in
`capture.cu`. The 61,440-byte capture has SHA-256
`9352efbef94a500d08dec7260328e3c10195627f3f2ede35049785287441d236`.

CTest checks the digest and every field against the independent oracle,
then compares the emulator output byte for byte. It also changes the
nested meta-group rank at row 128 and verifies the intended diagnostic.
Cross-warp rendezvous and collectives still need execution captures.
The candidate implements metadata only.

From the repository root, reuse the normal build directory for each
configuration and the shared compiler launcher. Run:

```bash
python3 -IB tests/cooperative_groups/multiwarp_tiles/measure_cuda.py --launcher "$CACHE"
cmake --build "$build" --target cg_multiwarp_tiles cooperative_groups_test
ctest --test-dir "$build" -R '^(cg_multiwarp_tile_metadata|cooperative_groups_gb10)$' -V
```

## Installed metadata replay

Configure this directory as a standalone CMake project with
`CMAKE_PREFIX_PATH` set to the relocated emulator package. Build the
consumer and run `ctest -R '^cg_multiwarp_tile_metadata$' -V`. It reuses
the metadata checker, retained GB10 capture, wrong-rank controls and
invalid-partition and shuffle diagnostics from the in-tree test.
