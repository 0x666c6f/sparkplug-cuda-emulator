# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 709 3D mipmapped surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 709) of
3D mipmapped array surface access across two mip levels (`4x4x4` and `2x2x2`,
unsigned 32-bit, `cudaArraySurfaceLoadStore`) against a relocated installation
of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (576/576 bytes; two 288-byte snapshots):** Replays
  both the initial 72-word snapshot (`SHA-256
  25553e9c8a45fb1731e4ae74a46e5043410295868d92d7fa619b6861aba6145a`) and the
  post-write 72-word snapshot (`SHA-256
  c4b3db3cf132a0cf34f88a0ed676e43b9396592026f018baf5544be4be066013`; combined
  `SHA-256 037af6d7f8b559c9eab8b24b1c4c2f9af3b2be0a137195a68b7b70a2b6ca2e66`)
  against the retained GB10 job 709 binaries.
- **First/last depth slices & boundary modes:** Verifies first (`z=0`) and last
  (`z=3` on level 0, `z=1` on level 1) depth slice `surf3Dwrite`/`surf3Dread`
  round trips, `cudaBoundaryModeZero` OOB zero reads & dropped writes,
  `cudaBoundaryModeClamp` OOB clamped reads & corner writes, and
  `cudaBoundaryModeTrap` traps on `z=-1` and `z=4`.
- **Wrong-slice-stride control:** `--wrong-slice-stride` (writing `z=2` instead
  of `z=3` on level 0) must be rejected with both exact diffs (`level 0 slice 2
  cell (2,1)` clobbered and `level 0 slice 3 cell (2,1)` missing write),
  matching the recorded GB10 job 709 control.

## Separation of GB10 API/refusal records from CPU staged surface I/O

On GB10 (`capture.cu`, job 709), `refused_3D_textureGather`,
`refused_3D_height0`, and `refused_level_oob` returned `cudaErrorInvalidValue`,
while all 19 valid runtime calls returned `cudaSuccess`, including
`cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject` (`captures/job709_api_statuses.txt`). The installed
CPU consumer stages each extracted level through `cudaMemcpy3D` into
`emu::Surface(cudaSurfaceType3D, ...)` while `check.py` validates the retained
GB10 API and refusal status records separately from the 576-byte snapshot
replay.

## Tests

Four literal tests. `surface_mipmap_3d_read` and `surface_mipmap_3d_write` run the consumer built in the build tree; `surface_mipmap_3d_read_installed` and `surface_mipmap_3d_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 709; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 709 ran.
