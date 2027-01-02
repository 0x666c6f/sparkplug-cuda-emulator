# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 730 1D layered mipmapped surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 730) of
1D layered mipmapped surface access across two mip levels and four layers
(`8x0x4` and `4x0x4`, unsigned 32-bit,
`cudaArrayLayered | cudaArraySurfaceLoadStore`) against a relocated installation
of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (384/384 bytes; two 192-byte snapshots):** Replays
  both the initial 48-word snapshot (`SHA-256
  71d0d7eda37f3e71453b5214dd8fb70b69e86d3ff3ddd151206eddfc69f884cb`) and the
  post-write 48-word snapshot (`SHA-256
  147793b7079474abea353d06dcef2034858eb52df142dc2a89a219a1e678bba3`; combined
  `SHA-256 1b15f5389cc0e86092607050131e109ae1a93ec36e29d50acaebd515396f3979`)
  against the retained GB10 job 730 binaries, plus all four `surf1DLayeredread`
  pre/post observations (`l0_first=11000002->dead0000`,
  `l0_last=14000005->beef0003`, `l1_first=21000001->cafe0000`,
  `l1_last=24000002->7fc00003`).
- **Wrong-layer control:** `--wrong-layer` (redirecting level 0's `layer=3`
  write to `layer=2`) must be rejected with both exact diffs (`level 0 layer 2
  cell 5` clobbered and `level 0 layer 3 cell 5` missing write), matching the
  recorded GB10 job 730 control.

## Separation of GB10 API/resource statuses from CPU staged surface I/O

On GB10 (`capture.cu`, job 730), all 18 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including `cudaArrayGetInfo` (`8x0x4`/`4x0x4`, `flags=0x3`)
and `cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject` (`captures/job730_api_statuses.txt`). The installed
CPU consumer stages each extracted level through `cudaMemcpy3D` into
`emu::Surface(cudaSurfaceType1DLayered, ...)` while `check.py` validates the
retained GB10 API/resource status records separately from the 384-byte snapshot
replay.

## Tests

Four literal tests. `surface_mipmap_1d_layered_read` and `surface_mipmap_1d_layered_write` run the consumer built in the build tree; `surface_mipmap_1d_layered_read_installed` and `surface_mipmap_1d_layered_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 730; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 730 ran.
