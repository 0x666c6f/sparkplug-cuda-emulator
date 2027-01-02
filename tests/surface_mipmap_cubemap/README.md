# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 658 cubemap mipmap surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 658) of
cubemap surface face isolation across two extracted mipmap levels with all six
faces (`4x4x6` and `2x2x6`, unsigned 32-bit,
`cudaArrayCubemap | cudaArraySurfaceLoadStore`) against a relocated installation
of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (960/960 bytes; two 120-word snapshots):** Replays
  both the initial 120-word snapshot (`SHA-256
  c5ec6e15733096569b4eb6a05dbf1d32171f43af1c2a6a894b25492081754804`) and the
  post-write 120-word snapshot (`SHA-256
  02b0ce58b8f597421b371f6f15526df94bf728831a369b8710a10ee7d880d57d`; combined
  `SHA-256 026ca6c2efb3bd591ec98d0fc35e5a16c528b4910c54f8dfb826f2264a7dadc9`)
  against the retained GB10 job 658 binaries, plus pre- and post-write
  `surfCubemapread` observations (`14000006 -> deadbeef`).
- **Independent face-3 write and preserved-word checks:** Confirms the targeted
  write modifies only `(level=0, face=3, cell=(2,1))` while preserving all
  119/119 other words (15/15 other face-3 words, 80/80 words across neighboring
  faces 0, 1, 2, 4, 5, and 24/24 words across all 6 faces of level 1).
- **Swapped-face control:** `--swapped-face` (redirecting face 3 to face 4)
  must fail with both exact diffs (`level 0 face 3 cell (2,1)` missing write
  and `level 0 face 4 cell (2,1)` unintended write), matching the recorded GB10
  job 658 control (`captures/job658_swapped_face.txt`).

## Separation of API and resource status records from CPU staged surface I/O

On GB10 (`capture.cu`, job 658), all 20 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including `cudaArrayGetInfo` (`4x4x6`/`2x2x6`, `flags=0x6`)
and direct binding via `cudaCreateSurfaceObject`,
`cudaGetSurfaceObjectResourceDesc`, and `cudaDestroySurfaceObject`
(`captures/job658_api_statuses.txt`).

The installed emulator supports `cudaMallocMipmappedArray`,
`cudaGetMipmappedArrayLevel`, `cudaArrayGetInfo`, `cudaMemcpy3D`, and
`cudaFreeMipmappedArray`, but lacks public declarations and symbols for
`cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject`. The relocated CPU consumer therefore stages the
selected extracted cubemap level through host memory into
`emu::Surface(cudaSurfaceTypeCubemap, ...)`, while `check.py` validates the
retained GB10 API and resource status records separately from the 960-byte
snapshot replay.

## Tests

Four literal tests. `surface_mipmap_cubemap_read` and `surface_mipmap_cubemap_write` run the consumer built in the build tree; `surface_mipmap_cubemap_read_installed` and `surface_mipmap_cubemap_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 658; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 658 ran.
