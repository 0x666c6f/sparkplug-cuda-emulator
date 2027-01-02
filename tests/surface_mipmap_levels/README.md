# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 590 mipmap-level surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` dev job 590) of
surface reads and writes across two extracted mipmap levels (`8x6` and `4x3`,
unsigned 32-bit, `cudaArraySurfaceLoadStore`) against a relocated installation
of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (480/480 bytes):** Replays both 60-word snapshots
  (48 words of level 0 + 12 words of level 1 after each successive write at
  `(1,1)`) against the retained GB10 job 590 binary (`SHA-256
  fc20cfe10248e089717745986ee060f604f5073a12407de6459d61720f9101a7`), plus both
  pre- and post-write `surf2Dread` observations (`11000009 -> deadbeef` on
  level 0, `22000005 -> 7fc01234` on level 1).
- **Independent target write and untouched neighbor checks:** Confirms step 0
  modifies only level 0 `(1,1)` while leaving all 47 other level-0 words and
  all 12 neighboring level-1 words untouched, and step 1 modifies only level 1
  `(1,1)` while leaving all 11 other level-1 words and all 48 neighboring
  level-0 words untouched.
- **Wrong-level control:** Redirecting the step 0 write to level 1 must be
  caught with both exact diffs (`level 0 cell (1,1): expected deadbeef, got
  11000009` and `level 1 cell (1,1): expected 22000005, got deadbeef`),
  matching the recorded GB10 job 590 control.

## Separation of GB10 lifecycle statuses from CPU staged surface I/O

On GB10 (`capture.cu`, job 590), all 26 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including direct binding of each extracted `cudaArray_t` via
`cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject` (`captures/job590_api_statuses.txt`).

The installed emulator currently provides public `cudaMallocMipmappedArray`,
`cudaGetMipmappedArrayLevel`, `cudaArrayGetInfo`, `cudaMemcpy3D`, and
`cudaFreeMipmappedArray`, but lacks public declarations and symbols for
`cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, and
`cudaDestroySurfaceObject`. The installed CPU consumer therefore stages the
selected extracted level through host memory into `emu::Surface`, while
`check.py` validates the retained GB10 surface-object lifecycle statuses
separately from the 480-byte snapshot comparison.

## Tests

Four literal tests. `surface_mipmap_levels_read` and `surface_mipmap_levels_write` run the consumer built in the build tree; `surface_mipmap_levels_read_installed` and `surface_mipmap_levels_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 590; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is the source of GB10 jobs 590 and 2650 (see below).

Job 590 ran this source without its first line (the license comment). Gate job 2650 ran `capture.cu` exactly as it is here
(`nvcc -std=c++17 -arch=sm_121a capture.cu`), and all four of its outputs are byte for byte those of job 590 in `captures/`.
