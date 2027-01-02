# Cooperative groups on a block or within one warp

The same kernel source runs on the CPU and on a GB10. The two launch paths
write little-endian 32-bit words. The inputs are generated in groups.cpp.
The SHA-256 digests in check.py pin both parts of the device result. There
is no CUDA toolkit dependency in the CPU build.

| Part | Layout | Bytes |
| --- | --- | ---: |
| Dense | 2 × 2 × 2 blocks of 64 threads, 32 block words and six 192-word tile records per thread | 2,424,832 |
| Divergent | 192 masks × 32 lanes × 44 words, inactive lanes write only the input mask | 1,081,344 |

The dense kernel exercises cross-warp publication, block arrival/wait,
generic group dispatch, static and dynamic partitions, nested tiles and
parent type erasure. It sweeps every valid source and offset in widths 1,
2, 4, 8, 16 and 32. The shuffled data include 32-byte packets, 64-bit
values and floating-point bit patterns including signed zeros, infinities,
subnormals and distinct NaNs. Each invocation also checks votes, matches
and the numbering of binary and labeled subgroups.

Divergent cases cover every singleton, every single missing lane, every
nonempty prefix, alternating lanes and deterministic irregular masks.
They exercise all group sizes and include partial final subgroups. The
test independently checks lane ranks, ballots and indexed shuffles, runs
15 block/warp schedules and rejects a one-bit fault and invalid widths.

## Reproducing the capture

From the repository root, using CUDA 13.5 and a GB10 in the GPU queue:

```sh
nvcc -arch=sm_121a -std=c++17 -x cu tests/cooperative_groups/groups.cpp -o capture
gpuq run --class gate --owner emu-cooperative-groups --name cg-block-tiles -- bash -c './capture > gb10.bin'
sha256sum gb10.bin
```

The complete result hashes to
`36aac3d0880cef558b851348b226e60073b3595124d96f26afbacaaf00af7a64`.
To compare a local build directly, run `build/cooperative_groups_test > cpu.bin`
and `cmp gb10.bin cpu.bin`. CTest uses the two separate digests.

## Limits

The launcher requires one-dimensional blocks with a whole number of warps.
Use converged calls for each collective. The emulator forms coalesced groups
from lanes waiting at the same compiled call site. Different GPU schedules
or compiler reconvergence can give different memberships. These masks
exercise a single converged call after nonmembers exit. They are a sample
of the 32-bit mask space. Group handles are source-level types with no
device ABI guarantee. The generic thread_group::num_threads declaration
has no definition in the inspected toolkit header and is outside this
capture. Matches support 32- and 64-bit arithmetic values. Single-warp
shuffles support trivially copyable values up to 32 bytes. Out-of-group
sources for sparse groups and cross-tile XOR reads are rejected.

Grid groups (grid_sync, grid_query), cluster groups (cluster), multi-warp
tiles, invoke, group reductions and scans (collectives and the per-case
folders) and memcpy_async with wait and wait_prior (memcpy_async_*) have
fixtures of their own. Scratch memory and thread scope constants are
outside this implementation. Including this header opts into the
emulator builtins. No changes to the scheduler or its memory ordering are
required.
