# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 622 layered mipmap surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 622) of
layered surface reads and writes across two extracted mipmap levels with three
layers each (`8x6x3` and `4x3x3`, unsigned 32-bit,
`cudaArrayLayered | cudaArraySurfaceLoadStore`) against a relocated installation
of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (1,440/1,440 bytes; two 180-word snapshots):** Replays
  both 180-word snapshots (144 words of level 0 + 36 words of level 1 after each
  targeted `surf2DLayeredwrite`) against the retained GB10 job 622 binary
  (`SHA-256 1720ddca9c31ee8f54e63136826e9508ffd9d5e07ae99b3bac780a9085c838d7`),
  plus both pre- and post-write `surf2DLayeredread` observations
  (`1020000a -> deadbeef` on step 0, `20300005 -> 7fc01234` on step 1).
- **Independent target write and untouched layer/level checks:** Confirms step 0
  writes only `(level=0, layer=1, cell=(2,1))` while preserving all 179/179
  other words across all other layers and levels, and step 1 writes only
  `(level=1, layer=2, cell=(1,1))` while preserving all 179/179 other words.
- **Wrong-layer and wrong-level controls:** Both `--wrong-layer` (redirecting
  step 0 to level 0 layer 2) and `--wrong-level` (redirecting step 0 to level 1
  layer 1) must fail with the exact 2-cell diffs matching the recorded GB10 job
  622 controls (`captures/job622_controls.txt`).

## Separation of public resource/API records from CPU staged surface I/O

On GB10 (`capture.cu`, job 622), all 26 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including `cudaArrayGetInfo` (`8x6x3`/`4x3x3`, `flags=0x3`)
and direct binding via `cudaCreateSurfaceObject`,
`cudaGetSurfaceObjectResourceDesc`, and `cudaDestroySurfaceObject`
(`captures/job622_api_statuses.txt`).

The installed emulator supports `cudaMallocMipmappedArray`,
`cudaGetMipmappedArrayLevel`, `cudaArrayGetInfo`, `cudaMemcpy3D`, and
`cudaFreeMipmappedArray`, but lacks public declarations and symbols for
`cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject`. The relocated CPU consumer therefore stages the
selected extracted level through host memory into
`emu::Surface(cudaSurfaceType2DLayered, ...)`, while `check.py` validates the
retained GB10 public resource and API status records separately from the
1,440-byte snapshot replay.

## Tests

Four literal tests. `surface_mipmap_layered_read` and `surface_mipmap_layered_write` run the consumer built in the build tree; `surface_mipmap_layered_read_installed` and `surface_mipmap_layered_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 622; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 622 ran.
