# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 691 layered cubemap mipmap surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 691) of
layered cubemap mipmap cube-stride isolation across two mip levels, two cubes,
and all six faces (`4x4x12` and `2x2x12`, unsigned 32-bit,
`cudaArrayCubemap | cudaArrayLayered | cudaArraySurfaceLoadStore`) against a
relocated installation of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (2,880/2,880 bytes; three 240-word snapshots):**
  Replays `initial` (960 bytes, `1200a80771669d1f`), `after_cube0` (960 bytes,
  `99933dd606f4dad2`), and `after_cube1` (960 bytes, `5c100b4454bb3f9d`;
  combined SHA-256 `b0fc3bc7f881841a9a0248b2f15e85181c6747f536bd9333971eb271effb1d0c`)
  against the retained GB10 job 691 binary, plus pre- and post-write
  `surfCubemapLayeredread` observations (`11300006 -> deadbeef` at `layerface=2`,
  `12300006 -> 7fc01234` at `layerface=8`).
- **Cube-stride & neighbor preservation:** Confirms step 0 modifies only
  `(level=0, cube=0, face=2, cell=(2,1))` while preserving all 239/239 other
  words across neighboring faces, cube 1, and level 1, and step 1 modifies only
  `(level=0, cube=1, face=2, cell=(2,1))` while preserving all 239/239 other
  words (including cube 0's earlier write).
- **Wrong-cube-stride control:** `--wrong-stride` (aliasing cube 1 face 2 onto
  cube 0 face 2 at `layerface=2`) must fail with both exact diffs matching the
  recorded GB10 job 691 control (`captures/job691_wrong_stride.txt`).

## Separation of API and resource status records from CPU staged surface I/O

On GB10 (`capture.cu`, job 691), all 28 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including `cudaArrayGetInfo` (`4x4x12`/`2x2x12`, `flags=0x7`)
and direct binding via `cudaCreateSurfaceObject`,
`cudaGetSurfaceObjectResourceDesc`, and `cudaDestroySurfaceObject`
(`captures/job691_api_statuses.txt`).

The installed emulator supports `cudaMallocMipmappedArray`,
`cudaGetMipmappedArrayLevel`, `cudaArrayGetInfo`, `cudaMemcpy3D`, and
`cudaFreeMipmappedArray`, but lacks public declarations and symbols for
`cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject`. The relocated CPU consumer therefore stages the
selected extracted layered cubemap level through host memory into
`emu::Surface(cudaSurfaceTypeCubemapLayered, ...)`, while `check.py` validates
the retained GB10 API and resource status records separately from the
2,880-byte snapshot replay.

## Tests

Four literal tests. `surface_mipmap_cubemap_layered_read` and `surface_mipmap_cubemap_layered_write` run the consumer built in the build tree; `surface_mipmap_cubemap_layered_read_installed` and `surface_mipmap_cubemap_layered_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 691; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 691 ran.
